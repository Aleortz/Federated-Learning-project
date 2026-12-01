"""
Entorno de red SINTETICO para evaluar las politicas de seleccion del agregador sin sockets.

En 127.0.0.1 la red es ideal y todos los peers serian iguales: el bandit no tendria nada que
aprender. Aqui cada peer tiene un perfil (ancho de banda, latencia, probabilidad de caida)
generado con semilla, y el perfil CAMBIA durante el experimento (eventos): el mejor peer se
degrada, otro se cae unas rondas, otro mejora. Esto es lo que justifica el olvido de D-UCB.

Modelo de tiempo de una ronda con agregador A y K participantes (mensajes de B bytes):
    subida  = max( max_j (lat_j + lat_A + B/bw_j),  (K-1)*B/bw_A )   updates hacia A
    bajada  = (K-1)*B/bw_A + max_j(lat_j + lat_A)                    global desde A
    T       = (subida + bajada + t_agregacion) * jitter,  jitter ~ LogNormal(0, sigma)
Con probabilidad p_caida(A) el agregador falla: la ronda dura el deadline y fallo=True.

El cuello de botella es el enlace del agregador (recibe K-1 updates y difunde K-1 globales),
por eso elegir bien al agregador importa. Unidades: segundos, bytes, Mbps.
"""
import math
from dataclasses import dataclass, field, replace

import numpy as np

BYTES_MODELO = 170_000       # AG News, softmax-4 con 2048 rasgos en JSON (seccion 5.1 del diseno)


@dataclass
class Perfil:
    bw_mbps: float
    lat_s: float
    p_caida: float
    disponible: bool = True


@dataclass
class Evento:
    """Desde la ronda `ronda` (inclusive) el peer pasa a tener los campos indicados."""
    ronda: int
    peer: str
    cambios: dict = field(default_factory=dict)


class EntornoRed:
    def __init__(self, perfiles, eventos=(), bytes_modelo=BYTES_MODELO, deadline_s=30.0,
                 t_agregacion_s=0.01, jitter=0.1, seed=0):
        self.base = dict(perfiles)
        self.eventos = eventos
        self.bytes, self.deadline, self.t_agg, self.jitter = bytes_modelo, deadline_s, t_agregacion_s, jitter
        self.rng = np.random.default_rng(seed)

    @property
    def peers(self):
        return sorted(self.base)

    @property
    def eventos(self):
        return self._eventos

    @eventos.setter
    def eventos(self, eventos):
        self._eventos = sorted(eventos, key=lambda e: e.ronda)
        self._cache = {}

    def perfiles(self, ronda):
        """Perfiles vigentes en la ronda (1-indexada) tras aplicar los eventos."""
        if ronda not in self._cache:
            p = dict(self.base)
            for e in self._eventos:
                if e.ronda <= ronda:
                    p[e.peer] = replace(p[e.peer], **e.cambios)
            self._cache[ronda] = p
        return dict(self._cache[ronda])

    def disponibles(self, ronda):
        return [k for k, v in sorted(self.perfiles(ronda).items()) if v.disponible]

    def tiempo_esperado(self, agregador, ronda):
        """Tiempo de ronda sin jitter ni caidas (lo usa el oraculo para el regret)."""
        p = self.perfiles(ronda)
        part = [k for k in sorted(p) if p[k].disponible]
        a = p[agregador]
        otros = [p[k] for k in part if k != agregador]
        if not otros:
            return self.t_agg
        tx = lambda bw: self.bytes * 8 / (bw * 1e6)                       # noqa: E731
        enlace_a = len(otros) * tx(a.bw_mbps)
        subida = max(max(o.lat_s + a.lat_s + tx(o.bw_mbps) for o in otros), enlace_a)
        bajada = enlace_a + max(o.lat_s + a.lat_s for o in otros)
        return min(subida + bajada + self.t_agg, self.deadline)

    def recompensa_esperada(self, agregador, ronda, f_recompensa):
        """E[r] = (1-p) * r(T_esperado) + p * r(fallo); sin el termino de equidad."""
        a = self.perfiles(ronda)[agregador]
        r_ok = f_recompensa(self.tiempo_esperado(agregador, ronda), self.deadline, False, 0.0)
        r_fallo = f_recompensa(self.deadline, self.deadline, True, 0.0)
        return (1 - a.p_caida) * r_ok + a.p_caida * r_fallo

    def ejecutar_ronda(self, agregador, ronda):
        """Devuelve (t_ronda, fallo) observados con ruido. Avanza el RNG del entorno."""
        p = self.perfiles(ronda)[agregador]
        if not p.disponible:
            raise ValueError(f"{agregador} no esta disponible en la ronda {ronda}")
        if self.rng.random() < p.p_caida:
            return self.deadline, True
        t = self.tiempo_esperado(agregador, ronda) * float(self.rng.lognormal(0.0, self.jitter))
        return min(t, self.deadline), False


def escenario_dinamico(n_peers=10, rondas=50, seed=0, bw=(1.0, 100.0), lat=(0.005, 0.08),
                       p_caida_max=0.2, **kw):
    """
    Perfiles con semilla (bw log-uniforme, latencia y p_caida uniformes) y tres eventos:
      - a 2/5 de las rondas el MEJOR peer se degrada (bw / 40, p_caida 0.3);
      - a 2/5 un peer mediocre mejora (pasa a ser el nuevo mejor);
      - de 1/2 a 3/5 un peer intermedio se cae (no disponible).
    """
    rng = np.random.default_rng(seed)
    ids = [f"P{i + 1:02d}" for i in range(n_peers)]
    perfiles = {k: Perfil(bw_mbps=float(math.exp(rng.uniform(math.log(bw[0]), math.log(bw[1])))),
                          lat_s=float(rng.uniform(*lat)), p_caida=float(rng.uniform(0, p_caida_max)))
                for k in ids}
    env = EntornoRed(perfiles, seed=seed + 1, **kw)
    from common.agente_ducb import recompensa
    orden = sorted(ids, key=lambda k: -env.recompensa_esperada(k, 1, recompensa))
    mejor, mediocre, intermedio = orden[0], orden[len(orden) * 3 // 4], orden[len(orden) // 2]
    r_cambio, r_caida, r_vuelta = max(2, rondas * 2 // 5), max(2, rondas // 2), max(3, rondas * 3 // 5)
    env.eventos = sorted([
        Evento(r_cambio, mejor, {"bw_mbps": perfiles[mejor].bw_mbps / 40, "p_caida": 0.3}),
        Evento(r_cambio, mediocre, {"bw_mbps": bw[1], "lat_s": lat[0], "p_caida": 0.0}),
        Evento(r_caida, intermedio, {"disponible": False}),
        Evento(r_vuelta, intermedio, {"disponible": True}),
    ], key=lambda e: e.ronda)
    env.info = {"mejor_inicial": mejor, "nuevo_mejor": mediocre, "cae": intermedio,
                "ronda_cambio": r_cambio, "ronda_caida": r_caida, "ronda_vuelta": r_vuelta}
    return env


def simular_politica(politica, env, rondas, f_recompensa, beta=0.0):
    """
    Corre `rondas` selecciones de `politica` en `env`. Devuelve una lista de filas:
    ronda, elegido, optimo, t_ronda, fallo, reward, r_esperada, r_optima, regret.
    El regret se mide con la recompensa esperada SIN equidad (lo que se paga en tiempo).
    """
    filas = []
    for t in range(1, rondas + 1):
        disp = env.disponibles(t)
        a = politica.seleccionar(disp, {})
        t_ronda, fallo = env.ejecutar_ronda(a, t)
        cuota = politica.cuota(a) if hasattr(politica, "cuota") else 0.0
        r = f_recompensa(t_ronda, env.deadline, fallo, cuota, beta)
        politica.actualizar(a, r)
        esp = {k: env.recompensa_esperada(k, t, f_recompensa) for k in disp}
        optimo = max(disp, key=esp.get)
        filas.append({"ronda": t, "elegido": a, "optimo": optimo, "t_ronda": t_ronda, "fallo": fallo,
                      "reward": r, "r_esperada": esp[a], "r_optima": esp[optimo],
                      "regret": esp[optimo] - esp[a]})
    return filas
