"""
Tercera politica (propuesta del equipo): agente Discounted UCB (D-UCB) para elegir el
agregador de cada ronda.

Formulacion como bandit de K brazos
-----------------------------------
- Brazo k     = peer k; accion a_t = agregador de la ronda t.
- Recompensa  = r_t (ver `recompensa`), medida al cerrar la ronda: tiempo de ronda,
                fallo del agregador y un termino de equidad. En [-1, 0].
- Agente miope: maximiza la recompensa INMEDIATA (la eleccion de hoy casi no cambia el
  estado futuro). No confundir con gamma de abajo.

D-UCB (Garivier y Moulines, 2011)
---------------------------------
Las observaciones viejas pesan menos: en cada ronda todo se multiplica por gamma (0 < gamma <= 1).

    N_k   = sum_s gamma^(t-s) * 1[a_s = k]                  conteo descontado
    r̄_k  = (1/N_k) * sum_s gamma^(t-s) * r_s * 1[a_s = k]   media descontada
    n_t   = sum_k N_k
    a_t   = argmax_k  r̄_k + c * sqrt( ln(n_t) / N_k )

- Memoria efectiva ~ 1 / (1 - gamma) rondas (gamma = 0.95 -> ~20 rondas).
- gamma = 1 es UCB1 clasico (sin olvido): sirve de ablacion.
- Si un peer deja de elegirse, su N_k decae y su bono crece: el agente vuelve a probarlo
  (asi detecta peers que se recuperan).
- Determinista: primero prueba cada peer una vez (orden alfabetico); empates -> menor ID.
  `seed` solo se guarda por compatibilidad con crear_politica.

Uso desde el orquestador
------------------------
    pol = crear_politica("bandit", seed, c=0.05, gamma=0.95)
    a = pol.seleccionar(disponibles, telemetria)
    ...  ronda  ...
    r = recompensa(t_ronda, t_ref=deadline, fallo=no_llego_round_report, cuota=pol.cuota(a))
    pol.actualizar(a, r)
    pol.traza[-1]  -> fila para policy_trace.csv
"""
import math

from common.politicas import Politica, _candidatos

C_DEFECTO = 0.05
GAMMA_DEFECTO = 0.95
BETA_DEFECTO = 0.1


def recompensa(t_ronda, t_ref, fallo=False, cuota=0.0, beta=BETA_DEFECTO, penal_fallo=1.0):
    """
    r_t = -T_t / T_ref - beta * f_t        si el agregador cumplio
    r_t = -penal_fallo                     si fallo (no envio round_report antes del deadline)
    recortada a [-1, 0].

    t_ronda: segundos desde round_plan hasta round_report (lo mide el orquestador).
    t_ref:   normalizador; por defecto el deadline de la ronda (round_timeout).
    cuota:   f_t = fraccion (descontada) de rondas recientes que este peer ya agrego
             (BanditDUCB.cuota). Penaliza cargar siempre al mismo peer.
    """
    if t_ref <= 0:
        raise ValueError("t_ref debe ser > 0")
    if fallo:
        r = -penal_fallo
    else:
        r = -max(t_ronda, 0.0) / t_ref - beta * cuota
    return float(min(0.0, max(-1.0, r)))


class BanditDUCB(Politica):
    nombre = "bandit"

    def __init__(self, c=C_DEFECTO, gamma=GAMMA_DEFECTO, seed=0):
        if c < 0:
            raise ValueError("c debe ser >= 0")
        if not 0 < gamma <= 1:
            raise ValueError("gamma debe estar en (0, 1]")
        self.c, self.gamma, self.seed = float(c), float(gamma), seed
        self.N = {}          # conteo descontado por peer
        self.S = {}          # suma descontada de recompensas por peer
        self.visitas = {}    # veces elegido (sin descuento): para la exploracion inicial
        self.t = 0           # rondas en que se selecciono
        self.traza = []      # una fila por seleccion (policy_trace.csv)

    # -------------------------------------------------------------- consultas
    def media(self, k):
        return self.S[k] / self.N[k] if self.N.get(k, 0) > 0 else 0.0

    def indices_ucb(self, disponibles):
        """{peer: indice UCB} para los peers ya explorados (los otros: +inf)."""
        n_t = sum(self.N.values())
        log_n = math.log(max(n_t, 1.0 + 1e-12))
        ucb = {}
        for k in disponibles:
            if self.visitas.get(k, 0) == 0 or self.N.get(k, 0) <= 0:
                ucb[k] = math.inf
            else:
                ucb[k] = self.media(k) + self.c * math.sqrt(log_n / self.N[k])
        return ucb

    def cuota(self, k):
        """f_k = N_k / sum_j N_j: peso reciente de k como agregador (0 si aun no hay datos)."""
        total = sum(self.N.values())
        return self.N.get(k, 0.0) / total if total > 0 else 0.0

    # -------------------------------------------------------------- contrato Politica
    def seleccionar(self, disponibles, telemetria=None):
        disp = _candidatos(disponibles)
        self.t += 1
        sin_probar = [k for k in disp if self.visitas.get(k, 0) == 0]
        ucb = self.indices_ucb(disp)
        if sin_probar:
            elegido, motivo = sin_probar[0], "exploracion_inicial"
        else:
            elegido = max(disp, key=ucb.get)              # disp ordenado: empate -> menor ID
            mejor_media = max(disp, key=self.media)
            motivo = "explotacion" if elegido == mejor_media else "exploracion_ucb"
        self.traza.append({
            "seleccion": self.t,
            "disponibles": disp,
            "elegido": elegido,
            "motivo": motivo,
            "ucb": {k: (None if math.isinf(v) else round(v, 6)) for k, v in ucb.items()},
            "media": {k: round(self.media(k), 6) for k in disp},
            "N": {k: round(self.N.get(k, 0.0), 6) for k in disp},
            "reward": None,
        })
        return elegido

    def actualizar(self, agregador, recompensa):
        r = float(recompensa)
        if not math.isfinite(r):
            raise ValueError("recompensa no finita")
        for k in self.N:                       # olvido: todo lo anterior pesa gamma veces menos
            self.N[k] *= self.gamma
            self.S[k] *= self.gamma
        self.N[agregador] = self.N.get(agregador, 0.0) + 1.0
        self.S[agregador] = self.S.get(agregador, 0.0) + r
        self.visitas[agregador] = self.visitas.get(agregador, 0) + 1
        if self.traza and self.traza[-1]["elegido"] == agregador and self.traza[-1]["reward"] is None:
            self.traza[-1]["reward"] = r

    # -------------------------------------------------------------- checkpoints
    def estado(self):
        return {"c": self.c, "gamma": self.gamma, "t": self.t,
                "N": dict(self.N), "S": dict(self.S), "visitas": dict(self.visitas)}

    def cargar(self, estado):
        if not estado:
            return
        self.c, self.gamma, self.t = estado["c"], estado["gamma"], estado["t"]
        self.N, self.S = dict(estado["N"]), dict(estado["S"])
        self.visitas = dict(estado["visitas"])
