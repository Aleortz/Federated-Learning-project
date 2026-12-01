"""Comunicacion segura del FL semidescentralizado: transporte, troceado, bytes, malla y claves."""
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from common import fl_config, transporte
from common import protocol as P
from common.agente_ducb import BanditDUCB
from common.politicas import desde_config
from common.simulacion import claves_temporales, puerto_libre

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# =====================================================================
#  Serializacion
# =====================================================================
def test_empaquetar_ida_y_vuelta_y_compatibilidad():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(2048, 4))
    p = transporte.empaquetar(W)
    assert p["enc"] == "f32b64" and p["shape"] == [2048, 4]
    np.testing.assert_allclose(transporte.desempaquetar(p), W, rtol=1e-6, atol=1e-7)
    p64 = transporte.empaquetar(W, "f64b64")
    np.testing.assert_array_equal(transporte.desempaquetar(p64), W)          # sin perdida
    assert transporte.desempaquetar(transporte.empaquetar(0.5)).shape == ()
    np.testing.assert_array_equal(transporte.desempaquetar([1.0, 2.0]), [1.0, 2.0])   # formato CenFL
    assert transporte.desempaquetar(3.0) == 3.0
    # mucho mas compacto que JSON de floats
    assert len(P.codificar({"type": "x", "W": p})) < len(P.codificar({"type": "x", "W": W})) / 3


def test_empaquetar_rechaza_basura():
    with pytest.raises(ValueError):
        transporte.empaquetar([1.0, np.nan])
    with pytest.raises(ValueError):
        transporte.empaquetar([1.0], "f16")
    p = transporte.empaquetar(np.ones(4))
    p["shape"] = [5]
    with pytest.raises(ValueError):
        transporte.desempaquetar(p)


# =====================================================================
#  Troceado
# =====================================================================
def _handoff_grande():
    rng = np.random.default_rng(1)
    W, vW = rng.normal(size=(2048, 4)), rng.normal(size=(2048, 4))
    msg = {"type": "state_handoff", "round": 7, "version": 6, "W": transporte.empaquetar(W),
           "b": transporte.empaquetar(np.zeros(4)),
           "server_state": {"vW": transporte.empaquetar(vW), "vb": transporte.empaquetar(np.zeros(4))}}
    return msg, W, vW


def test_trocear_y_reensamblar_en_desorden():
    msg, W, _ = _handoff_grande()
    assert len(P.codificar(msg)) > 80_000                       # ~87 KB: no cabe en un mensaje
    piezas = transporte.trocear(msg)
    assert len(piezas) >= 2 and all(len(x) <= transporte.LIMITE_JSON for x in piezas)
    assert all(P.tipo_de(x) == "state_handoff" for x in piezas)  # el contador lo atribuye bien
    ens = transporte.Ensamblador()
    trozos = [P.decodificar(x) for x in piezas]
    out = [ens.agregar(t) for t in reversed(trozos)]
    assert out[:-1] == [None] * (len(trozos) - 1)
    np.testing.assert_allclose(transporte.desempaquetar(out[-1]["W"]), W, rtol=1e-6, atol=1e-7)
    assert ens.pendientes == 0
    pequeno = {"type": "update", "round": 1}
    assert transporte.trocear(pequeno) == [P.codificar(pequeno)]
    assert ens.agregar(pequeno) is pequeno                       # lo que no es chunk pasa tal cual


def test_ensamblador_limites():
    ens = transporte.Ensamblador(caducidad_s=0.05, max_pendientes=1)
    c = {"type": "chunk", "msg_id": "a", "i": 0, "n": 2, "of": "x", "data": ""}
    assert ens.agregar(c) is None
    with pytest.raises(ValueError):
        ens.agregar({**c, "msg_id": "b"})                         # demasiados pendientes
    time.sleep(0.1)
    assert ens.agregar({**c, "msg_id": "b"}) is None              # el viejo caduco
    with pytest.raises(ValueError):
        ens.agregar({**c, "msg_id": "c", "i": 5})
    with pytest.raises(ValueError):
        ens.agregar({"type": "chunk", "msg_id": "d"})


def test_contador_bytes():
    c = P.ContadorBytes()
    c.sumar("tx", "update", "A", 100)
    c.sumar("tx", "update", "B", 50)
    c.sumar("rx", "global", "A", 30)
    assert c.total() == 180 and c.total("tx") == 150 and c.total(peer="A") == 130
    assert c.por_tipo("tx") == {"update": {"bytes": 150, "msgs": 2}}
    assert len(c.filas()) == 3
    assert P.tipo_de(b'{"type":"round_plan","round":1}') == "round_plan"
    assert P.tipo_de(b"no json") == "otro"


# =====================================================================
#  Malla con sockets reales (127.0.0.1)
# =====================================================================
@pytest.fixture
def malla(tmp_path):
    from common.malla import NodoMalla
    ids = ["ALEJO", "BRYAN", "ERICK", "FANTASMA"]               # FANTASMA: autorizado pero apagado
    claves_temporales(str(tmp_path), ids)
    nodos = {}
    for i in ids[:3]:
        nodos[i] = NodoMalla(i, keydir=str(tmp_path), port=puerto_libre(), bind_host="127.0.0.1").start()
    yield nodos, tmp_path
    for n in nodos.values():
        n.stop()


@pytest.mark.integration
def test_malla_mensaje_grande_en_ambos_sentidos_y_bytes(malla):
    nodos, _ = malla
    a, b = nodos["ALEJO"], nodos["BRYAN"]
    a.conectar("BRYAN", "127.0.0.1", b.port)
    msg, W, vW = _handoff_grande()
    assert a.send("BRYAN", msg) >= 2                            # viajo troceado
    r = b.recv(timeout=10)
    assert r is not None and r[0] == "ALEJO" and r[1]["type"] == "state_handoff"
    np.testing.assert_allclose(transporte.desempaquetar(r[1]["server_state"]["vW"]), vW, rtol=1e-6, atol=1e-7)
    # BRYAN responde por la sesion ENTRANTE, sin abrir una nueva
    b.send("ALEJO", {"type": "global", "round": 7, "version": 7})
    r2 = a.recv(timeout=10)
    assert r2 == ("BRYAN", {"type": "global", "round": 7, "version": 7})
    time.sleep(0.2)                                             # que lleguen los ACK
    tx = a.contador.por_tipo("tx")["state_handoff"]
    assert tx["bytes"] > len(P.codificar(msg)) and tx["msgs"] >= 2
    assert b.contador.por_tipo("rx")["state_handoff"] == tx      # mismo trafico visto desde ambos lados
    assert a.contador.total(tipo="handshake") == P.BYTES_HANDSHAKE_INI + P.BYTES_HANDSHAKE_RESP
    assert "BRYAN" in a.conectados() and "ALEJO" in b.conectados()


@pytest.mark.integration
def test_malla_permitir_descarta_no_participantes(malla):
    nodos, _ = malla
    a, b, e = nodos["ALEJO"], nodos["BRYAN"], nodos["ERICK"]
    b.permitir({"ERICK"})
    a.conectar("BRYAN", "127.0.0.1", b.port)
    e.conectar("BRYAN", "127.0.0.1", b.port)
    a.send("BRYAN", {"type": "update", "round": 1})
    e.send("BRYAN", {"type": "update", "round": 1})
    assert b.recv(timeout=10)[0] == "ERICK"
    assert b.recv(timeout=0.5) is None
    assert b.rechazados == [("ALEJO", "update")]


@pytest.mark.integration
def test_malla_probe(malla):
    nodos, _ = malla
    a = nodos["ALEJO"]
    targets = [{"id": k, "host": "127.0.0.1", "port": n.port} for k, n in nodos.items()]
    targets.append({"id": "FANTASMA", "host": "127.0.0.1", "port": puerto_libre()})
    res = a.probe(targets)
    assert set(res["ok"]) == {"BRYAN", "ERICK"} and res["fail"] == ["FANTASMA"]
    assert all(v >= 0 for v in res["ok"].values()) and set(res["handshake_s"]) == {"BRYAN", "ERICK"}


@pytest.mark.integration
def test_malla_rechaza_nodo_no_autorizado(malla, tmp_path_factory):
    from common.malla import NodoMalla
    nodos, keydir = malla
    otro = tmp_path_factory.mktemp("intruso")
    claves_temporales(str(otro), ["INTRUSO"])
    # el intruso conoce la publica real de BRYAN, pero BRYAN no conoce la suya
    with open(os.path.join(keydir, "authorized.txt")) as f:
        bryan = [x for x in f if x.startswith("BRYAN=")][0]
    with open(os.path.join(otro, "authorized.txt"), "a") as f:
        f.write(bryan)
    intruso = NodoMalla("INTRUSO", keydir=str(otro), port=puerto_libre(), bind_host="127.0.0.1")
    with pytest.raises(ConnectionError):
        intruso.conectar("BRYAN", "127.0.0.1", nodos["BRYAN"].port)
    with pytest.raises(ConnectionError):
        intruso.conectar("ALEJO", "127.0.0.1", nodos["ALEJO"].port)   # no tiene su publica
    intruso.stop()


# =====================================================================
#  Claves en malla (--export / --import) y configuracion
# =====================================================================
def _keys(keydir, *args):
    return subprocess.run([sys.executable, "-m", "common.keys", "--keydir", str(keydir), *args],
                          cwd=BASE, capture_output=True, text=True)


def test_keys_export_import_malla(tmp_path):
    dirs = {i: tmp_path / i for i in ("MASTER", "ALEJO", "BRYAN")}
    for i, d in dirs.items():
        assert _keys(d, "--genkey", i).returncode == 0
        assert _keys(d, "--export", str(tmp_path / f"{i}.pub")).returncode == 0
    todas = tmp_path / "claves_malla.txt"
    todas.write_text("".join((tmp_path / f"{i}.pub").read_text() for i in dirs))
    for d in dirs.values():
        r = _keys(d, "--import", str(todas))
        assert r.returncode == 0, r.stderr
        ids = {ln.split("=")[0] for ln in (d / "authorized.txt").read_text().splitlines() if "=" in ln and not ln.startswith("#")}
        assert ids == set(dirs)
    # lineas copiadas tal cual de --genkey tambien valen; una linea mala no modifica nada
    malo = tmp_path / "malo.txt"
    linea_alejo = (tmp_path / "ALEJO.pub").read_text().splitlines()[1]
    malo.write_text(f"python -m common.keys --addpub {linea_alejo}\nZED=04XYZ\n")
    antes = (dirs["MASTER"] / "authorized.txt").read_text()
    r = _keys(dirs["MASTER"], "--import", str(malo))
    assert r.returncode != 0 and (dirs["MASTER"] / "authorized.txt").read_text() == antes


def test_config_politica():
    cfg = fl_config.cargar(policy="bandit", bandit_c=0.2, bandit_gamma=0.9)
    pol = desde_config(cfg)
    assert isinstance(pol, BanditDUCB) and (pol.c, pol.gamma) == (0.2, 0.9)
    for malo in ({"policy": "x"}, {"bandit_gamma": 0.0}, {"bandit_c": -1}, {"listen_port": 0},
                 {"reward_beta": -0.1}):
        with pytest.raises(ValueError):
            fl_config.cargar(**malo)
