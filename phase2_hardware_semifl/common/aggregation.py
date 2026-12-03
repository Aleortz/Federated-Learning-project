"""
FedAvg, FedAvgM y validacion de actualizaciones locales (FedProx es local: common/model.py).

    w_{t+1} = sum_{k in S_t} (n_k / sum_{j in S_t} n_j) * w_k

S_t son SOLO los clientes con actualizacion valida en la ronda t. Si un cliente no
responde, el resto se reponderan (los pesos normalizados siguen sumando 1).
"""
import math

import numpy as np


class UpdateInvalido(ValueError):
    """Una actualizacion local no cumple el contrato (forma, finitud, n, ronda...)."""


def validar_parametros(W, b, n_features, n_classes=2):
    """
    Devuelve (W ndarray float64, b) o lanza UpdateInvalido.
    Binario (n_classes = 2, regresion logistica): W (d,) y b escalar (float).
    Multiclase (softmax, n_classes > 2): W (d, C) y b (C,) ndarray.
    """
    forma = (n_features,) if n_classes <= 2 else (n_features, n_classes)
    return _validar(W, b, forma)


def _validar(W, b, forma):
    try:
        W = np.asarray(W, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise UpdateInvalido(f"parametros no numericos: {e}")
    if len(forma) == 1:
        if W.shape != forma:
            raise UpdateInvalido(f"dimension incompatible: W {W.shape}, se esperaba ({forma[0]},)")
        if b.size != 1:
            raise UpdateInvalido(f"dimension incompatible: b {b.shape}, se esperaba un escalar")
        b = float(b.reshape(-1)[0])
        if not (np.all(np.isfinite(W)) and math.isfinite(b)):
            raise UpdateInvalido("parametros no finitos (NaN/Inf)")
        return W, b
    b = b.reshape(-1)
    if W.shape != forma or b.shape != (forma[1],):
        raise UpdateInvalido(f"dimension incompatible: W {W.shape}, b {b.shape}, se esperaba "
                             f"{forma} y ({forma[1]},)")
    if not (np.all(np.isfinite(W)) and np.all(np.isfinite(b))):
        raise UpdateInvalido("parametros no finitos (NaN/Inf)")
    return W, b


def validar_n(n):
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise UpdateInvalido(f"n de muestras invalido: {n!r}")
    return n


def pesos_fedavg(ns):
    """n_k / sum(n) para cada cliente; suman 1 dentro de la tolerancia numerica."""
    ns = [validar_n(n) for n in ns]
    if not ns:
        raise ValueError("no hay actualizaciones que agregar")
    total = sum(ns)
    w = [n / total for n in ns]
    assert abs(sum(w) - 1.0) < 1e-9
    return w


def fedavg(updates):
    """
    updates: lista de (W, b, n). Devuelve (W_global, b_global, pesos_normalizados).
    Exige formas identicas, valores finitos y n > 0. b_global es float en el modelo binario
    y un vector (C,) en el multiclase.
    """
    if not updates:
        raise ValueError("no hay actualizaciones que agregar")
    W0 = np.asarray(updates[0][0])
    forma = W0.shape if W0.ndim in (1, 2) else (-1,)
    validos = [(*_validar(W, b, forma), validar_n(n)) for W, b, n in updates]
    pesos = pesos_fedavg([n for _, _, n in validos])
    W = sum(p * w for p, (w, _, _) in zip(pesos, validos))
    b = sum(p * bb for p, (_, bb, _) in zip(pesos, validos))
    return W, (float(b) if np.ndim(b) == 0 else np.asarray(b, dtype=np.float64)), pesos


# =====================================================================
#  Metodos de agregacion (lo que hace el AGREGADOR de la ronda)
# =====================================================================
METODOS = ("fedavg", "fedprox", "fedavgm")


class AgregadorFedAvg:
    """
    FedAvg en el servidor. Tambien es el agregador de FedProx: FedProx solo cambia el
    entrenamiento LOCAL (termino proximal mu, ver common/model.py); el servidor promedia igual.
    Sin estado: da lo mismo que agregador de la ronda lo calcule.
    """
    con_estado = False

    def agregar(self, W_g, b_g, W_avg, b_avg):
        return W_avg, b_avg

    def estado(self):
        return None

    def cargar(self, estado):
        pass


class AgregadorFedAvgM:
    """
    FedAvgM (Hsu, Qi y Brown, 2019): momento en el servidor.

        delta_t = w_t - FedAvg(updates)          (pseudo-gradiente de la ronda)
        v_t     = beta * v_{t-1} + delta_t
        w_{t+1} = w_t - eta_s * v_t

    Con beta = 0 y eta_s = 1 es exactamente FedAvg. El estado v vive en el agregador de turno:
    en el semidescentralizado, cuando cambia el agregador, v se transfiere (state_handoff) o
    se pierde (variante reset). Ver worker_node/peer.py.
    """
    con_estado = True

    def __init__(self, beta=0.9, lr_servidor=1.0):
        if not 0 <= beta < 1:
            raise ValueError("server_momentum (beta) debe estar en [0, 1)")
        self.beta, self.lr = float(beta), float(lr_servidor)
        self.vW, self.vb = None, None

    def agregar(self, W_g, b_g, W_avg, b_avg):
        W_g, W_avg = np.asarray(W_g, dtype=np.float64), np.asarray(W_avg, dtype=np.float64)
        dW = W_g - W_avg
        db = np.asarray(b_g, dtype=np.float64) - np.asarray(b_avg, dtype=np.float64)
        if self.vW is None or np.shape(self.vW) != dW.shape:
            self.vW, self.vb = dW, db
        else:
            self.vW = self.beta * self.vW + dW
            self.vb = self.beta * self.vb + db
        W = W_g - self.lr * self.vW
        b = np.asarray(b_g, dtype=np.float64) - self.lr * self.vb
        return W, (float(b) if np.ndim(b) == 0 else b)

    def estado(self):
        if self.vW is None:
            return None
        return {"vW": np.array(self.vW), "vb": np.array(self.vb)}

    def cargar(self, estado):
        if not estado:
            self.vW, self.vb = None, None
            return
        vW = np.asarray(estado["vW"], dtype=np.float64)
        vb = np.asarray(estado["vb"], dtype=np.float64)
        if not (np.all(np.isfinite(vW)) and np.all(np.isfinite(vb))):
            raise UpdateInvalido("estado de momento no finito")
        self.vW, self.vb = vW, (float(vb.reshape(-1)[0]) if vb.size == 1 and vW.ndim == 1 else vb.reshape(-1))


def crear_agregador(method="fedavg", server_momentum=0.9, server_lr=1.0):
    if method in ("fedavg", "fedprox"):
        return AgregadorFedAvg()
    if method == "fedavgm":
        return AgregadorFedAvgM(server_momentum, server_lr)
    raise ValueError(f"metodo de agregacion desconocido: {method!r} (usa uno de {METODOS})")
