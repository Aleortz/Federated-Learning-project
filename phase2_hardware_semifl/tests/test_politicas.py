"""Politicas de seleccion del agregador: RR, Loteria y el agente D-UCB (sin red)."""
import math

import numpy as np
import pytest

from common.agente_ducb import BanditDUCB, recompensa
from common.entorno_red import EntornoRed, Evento, Perfil, escenario_dinamico, simular_politica
from common.politicas import Fija, Loteria, RoundRobin, crear_politica

PEERS = ["ALEJO", "BRYAN", "DAVID", "ERICK", "P5"]


# ---------------------------------------------------------------- RR, Loteria, fabrica
def test_round_robin_en_orden_y_salta_no_disponibles():
    rr = RoundRobin()
    assert [rr.seleccionar(PEERS) for _ in range(6)] == PEERS + ["ALEJO"]
    assert rr.seleccionar(["ALEJO", "DAVID", "P5"]) == "DAVID"      # BRYAN no esta
    assert rr.seleccionar(["ALEJO", "BRYAN"]) == "ALEJO"            # da la vuelta


def test_loteria_reproducible_y_solo_disponibles():
    a = [Loteria(7).seleccionar(PEERS) for _ in range(1)]
    l1, l2 = Loteria(7), Loteria(7)
    s1 = [l1.seleccionar(PEERS) for _ in range(30)]
    assert s1 == [l2.seleccionar(PEERS) for _ in range(30)]
    assert a[0] == s1[0]
    assert set(s1) == set(PEERS)                                    # uniforme: aparecen todos
    l3 = Loteria(7)
    assert all(l3.seleccionar(["BRYAN", "P5"]) in ("BRYAN", "P5") for _ in range(20))


def test_fabrica_y_errores():
    assert isinstance(crear_politica("rr", 1), RoundRobin)
    assert isinstance(crear_politica("lottery", 1), Loteria)
    assert isinstance(crear_politica("fixed", 1, agregador="BRYAN"), Fija)
    b = crear_politica("bandit", 1, c=0.5, gamma=0.9)
    assert isinstance(b, BanditDUCB) and (b.c, b.gamma) == (0.5, 0.9)
    with pytest.raises(ValueError):
        crear_politica("otra", 1)
    with pytest.raises(ValueError):
        RoundRobin().seleccionar([])
    with pytest.raises(ValueError):
        BanditDUCB(gamma=0)


# ---------------------------------------------------------------- recompensa
def test_recompensa_rango_y_orden():
    assert recompensa(0, 30) == 0.0
    assert recompensa(3, 30) == pytest.approx(-0.1)
    assert recompensa(3, 30, cuota=0.5, beta=0.2) == pytest.approx(-0.2)
    assert recompensa(1, 30, fallo=True) == -1.0
    assert recompensa(100, 30) == -1.0                              # recortada
    assert recompensa(1, 30) > recompensa(5, 30) > recompensa(5, 30, fallo=True)
    with pytest.raises(ValueError):
        recompensa(1, 0)


# ---------------------------------------------------------------- agente D-UCB
def _bandit_estacionario(medias, rondas, ruido=0.05, seed=0, **kw):
    rng = np.random.default_rng(seed)
    b = BanditDUCB(**kw)
    elegidos = []
    for _ in range(rondas):
        a = b.seleccionar(list(medias))
        b.actualizar(a, float(np.clip(medias[a] + rng.normal(0, ruido), -1, 0)))
        elegidos.append(a)
    return b, elegidos


def test_explora_cada_peer_una_vez_en_orden():
    b, elegidos = _bandit_estacionario({k: -0.5 for k in PEERS}, len(PEERS))
    assert elegidos == PEERS
    assert all(f["motivo"] == "exploracion_inicial" for f in b.traza)


def test_converge_al_mejor_peer():
    medias = {"ALEJO": -0.6, "BRYAN": -0.4, "DAVID": -0.05, "ERICK": -0.5, "P5": -0.3}
    _, elegidos = _bandit_estacionario(medias, 200)
    assert elegidos[-50:].count("DAVID") >= 40


def _degradacion(gamma, seed):
    """150 rondas con DAVID como mejor; luego DAVID se degrada y BRYAN pasa a ser el mejor.
    Devuelve (veces que elige a DAVID, veces que elige a BRYAN) en las 50 rondas siguientes."""
    rng = np.random.default_rng(seed)
    b = BanditDUCB(gamma=gamma)                                   # c por defecto
    medias = {"ALEJO": -0.6, "BRYAN": -0.3, "DAVID": -0.05, "ERICK": -0.5, "P5": -0.4}
    elegidos = []
    for t in range(200):
        if t == 150:
            medias["DAVID"], medias["BRYAN"] = -0.8, -0.05
        a = b.seleccionar(list(medias))
        b.actualizar(a, float(np.clip(medias[a] + rng.normal(0, 0.05), -1, 0)))
        elegidos.append(a)
    tras = elegidos[150:]
    return tras.count("DAVID"), tras.count("BRYAN")


def test_se_readapta_cuando_el_mejor_se_degrada():
    """D-UCB (gamma<1) abandona rapido al peer degradado; UCB1 (gamma=1) se queda pegado a el
    porque arrastra 150 observaciones buenas."""
    ducb = np.mean([_degradacion(0.95, s) for s in range(5)], axis=0)
    ucb1 = np.mean([_degradacion(1.0, s) for s in range(5)], axis=0)
    assert ducb[0] <= 6 and ducb[1] >= 40
    assert ucb1[0] > 3 * ducb[0]


def test_determinista():
    medias = {"ALEJO": -0.6, "BRYAN": -0.2, "DAVID": -0.1}
    assert _bandit_estacionario(medias, 60, seed=4)[1] == _bandit_estacionario(medias, 60, seed=4)[1]


def test_solo_elige_disponibles_y_reexplora_al_volver():
    b = BanditDUCB(c=0.3, gamma=0.9)
    for k in PEERS:
        b.seleccionar(PEERS)
        b.actualizar(k, -0.9 if k == "P5" else -0.5)
    for _ in range(40):                                            # P5 desaparece
        a = b.seleccionar(PEERS[:4])
        assert a != "P5"
        b.actualizar(a, -0.5)
    ucb = b.indices_ucb(PEERS)
    assert ucb["P5"] == max(ucb.values())                          # su bono crecio al olvidarlo
    assert b.seleccionar(PEERS) == "P5"


def test_olvido_descuenta_conteos():
    b = BanditDUCB(gamma=0.5)
    b.seleccionar(["A", "B"]); b.actualizar("A", -0.2)
    b.seleccionar(["A", "B"]); b.actualizar("B", -0.4)
    assert b.N == {"A": 0.5, "B": 1.0}
    assert b.media("A") == pytest.approx(-0.2) and b.media("B") == pytest.approx(-0.4)
    assert b.cuota("B") == pytest.approx(1 / 1.5)
    assert b.traza[-1]["reward"] == -0.4


def test_estado_y_cargar():
    b, _ = _bandit_estacionario({"A": -0.3, "B": -0.1}, 20)
    nuevo = BanditDUCB()
    nuevo.cargar(b.estado())
    assert nuevo.seleccionar(["A", "B"]) == b.seleccionar(["A", "B"])
    with pytest.raises(ValueError):
        b.actualizar("A", math.nan)


# ---------------------------------------------------------------- entorno sintetico
def test_entorno_el_enlace_del_agregador_domina():
    env = EntornoRed({"RAPIDO": Perfil(100, 0.01, 0.0), "LENTO": Perfil(1, 0.01, 0.0),
                      "MEDIO": Perfil(10, 0.01, 0.0)}, jitter=0.0)
    assert env.tiempo_esperado("RAPIDO", 1) < env.tiempo_esperado("MEDIO", 1) < env.tiempo_esperado("LENTO", 1)
    env.eventos = [Evento(5, "RAPIDO", {"disponible": False})]
    assert env.disponibles(4) == ["LENTO", "MEDIO", "RAPIDO"]
    assert env.disponibles(5) == ["LENTO", "MEDIO"]


def test_bandit_supera_a_rr_y_loteria_en_escenario_dinamico():
    regret = {"rr": [], "lottery": [], "bandit": []}
    for s in range(5):
        for nombre in regret:
            env = escenario_dinamico(10, 50, seed=s)
            filas = simular_politica(crear_politica(nombre, s), env, 50, recompensa)
            regret[nombre].append(sum(f["regret"] for f in filas))
    assert np.mean(regret["bandit"]) < np.mean(regret["rr"])
    assert np.mean(regret["bandit"]) < np.mean(regret["lottery"])
