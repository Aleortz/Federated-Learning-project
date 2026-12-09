"""
Politicas de seleccion del agregador (contrato: seccion 14.3 del documento de diseno).

En cada ronda el orquestador llama a
    agregador = politica.seleccionar(disponibles, telemetria)
y, cuando recibe el round_report (o vence el deadline), a
    politica.actualizar(agregador, recompensa)

    rr       Round-Robin: ciclo en orden alfabetico de ID, salta a los no disponibles.
    lottery  Loteria: uniforme entre disponibles, numpy.random.default_rng(seed).
    bandit   Agente D-UCB (common/agente_ducb.py): aprende de la recompensa medida.
    fixed    Siempre el mismo agregador (equivale al CenFL); util como linea base.

Ninguna politica toca la red: se pueden probar sin sockets.
"""
import numpy as np


class Politica:
    nombre = "base"

    def seleccionar(self, disponibles, telemetria=None):
        raise NotImplementedError

    def actualizar(self, agregador, recompensa):
        """No-op en las politicas que no aprenden."""

    def estado(self):
        """Estado serializable (JSON) para checkpoints; None si no hay nada que guardar."""
        return None

    def cargar(self, estado):
        pass


def _candidatos(disponibles):
    disp = sorted(set(disponibles))
    if not disp:
        raise ValueError("no hay peers disponibles para agregar")
    return disp


class RoundRobin(Politica):
    nombre = "rr"

    def __init__(self):
        self.ultimo = None

    def seleccionar(self, disponibles, telemetria=None):
        disp = _candidatos(disponibles)
        siguientes = [k for k in disp if self.ultimo is None or k > self.ultimo]
        self.ultimo = siguientes[0] if siguientes else disp[0]
        return self.ultimo

    def estado(self):
        return {"ultimo": self.ultimo}

    def cargar(self, estado):
        self.ultimo = (estado or {}).get("ultimo")


class Loteria(Politica):
    nombre = "lottery"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def seleccionar(self, disponibles, telemetria=None):
        disp = _candidatos(disponibles)
        return disp[int(self.rng.integers(len(disp)))]

    def estado(self):
        return {"rng": self.rng.bit_generator.state}         # el respaldo sigue la misma secuencia

    def cargar(self, estado):
        if estado and "rng" in estado:
            self.rng.bit_generator.state = estado["rng"]


class Fija(Politica):
    nombre = "fixed"

    def __init__(self, agregador=None):
        self.agregador = agregador

    def seleccionar(self, disponibles, telemetria=None):
        disp = _candidatos(disponibles)
        if self.agregador is None:
            self.agregador = disp[0]
        if self.agregador not in disp:
            raise ValueError(f"el agregador fijo {self.agregador} no esta disponible")
        return self.agregador

    def estado(self):
        return {"agregador": self.agregador}

    def cargar(self, estado):
        if estado and estado.get("agregador"):
            self.agregador = estado["agregador"]


def crear_politica(nombre, seed=0, **kw):
    """
    nombre: rr | lottery | bandit | fixed.
    kw del bandit: c, gamma (ver agente_ducb.BanditDUCB). kw de fixed: agregador.
    """
    if nombre == "rr":
        return RoundRobin()
    if nombre == "lottery":
        return Loteria(seed)
    if nombre == "bandit":
        from common.agente_ducb import BanditDUCB
        return BanditDUCB(seed=seed, **kw)
    if nombre == "fixed":
        return Fija(kw.get("agregador"))
    raise ValueError(f"politica desconocida '{nombre}' (rr | lottery | bandit | fixed)")


def desde_config(cfg, **kw):
    """Politica a partir de FLConfig (campos policy, seed, bandit_c, bandit_gamma)."""
    if cfg.policy == "bandit":
        kw = {"c": cfg.bandit_c, "gamma": cfg.bandit_gamma, **kw}
    if cfg.policy == "fixed" and getattr(cfg, "fixed_aggregator", ""):
        kw = {"agregador": cfg.fixed_aggregator, **kw}
    return crear_politica(cfg.policy, cfg.seed, **kw)
