"""
Resultados preliminares de las politicas de seleccion del agregador, SIN red: compara
Round-Robin, Loteria, UCB1 (D-UCB con gamma = 1, sin olvido) y el agente D-UCB en el
entorno sintetico dinamico de common/entorno_red.py (perfiles con semilla; a mitad del
experimento el mejor peer se degrada, otro mejora y otro se cae unas rondas).

    python -m scripts.sim_politicas                       # 10 peers, 50 rondas, 20 semillas
    python -m scripts.sim_politicas --peers 5 --rondas 30 --semillas 10 --beta 0.1

Salida en results/politicas/:
    resumen.csv        una fila por politica (media y desviacion entre semillas)
    por_ronda.csv      politica, semilla, ronda, elegido, optimo, t_ronda, fallo, reward, regret
    policy_trace.csv   traza del agente D-UCB (semilla 0): disponibles, elegido, motivo, UCB, media, N
    plots/regret_acumulado.png, plots/tiempo_acumulado.png, plots/elecciones_ducb.png

Regret = recompensa esperada del mejor peer disponible - la del elegido (sin el termino de
equidad). Es una simulacion: los numeros no son latencias reales.
"""
import argparse
import csv
import json
import os

import numpy as np

from common.agente_ducb import BETA_DEFECTO, C_DEFECTO, GAMMA_DEFECTO, BanditDUCB, recompensa
from common.entorno_red import escenario_dinamico, simular_politica
from common.politicas import Loteria, RoundRobin

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# paleta categorica validada (slots 1-4, orden fijo) y tintas de texto
COLORES = {"Round-Robin": "#257de0", "Loteria": "#f47230", "UCB1 (sin olvido)": "#00b894",
           "D-UCB (agente)": "#f2a600"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"


def politicas(seed, c, gamma):
    return {"Round-Robin": RoundRobin(), "Loteria": Loteria(seed),
            "UCB1 (sin olvido)": BanditDUCB(c=c, gamma=1.0, seed=seed),
            "D-UCB (agente)": BanditDUCB(c=c, gamma=gamma, seed=seed)}


def correr(peers, rondas, semillas, c, gamma, beta):
    filas, trazas, info = [], None, None
    for s in range(semillas):
        for nombre, pol in politicas(s, c, gamma).items():
            env = escenario_dinamico(peers, rondas, seed=s)
            for f in simular_politica(pol, env, rondas, recompensa, beta):
                filas.append({"politica": nombre, "semilla": s, **f})
            if s == 0 and nombre == "D-UCB (agente)":
                trazas, info = pol.traza, env.info
    return filas, trazas, info


def resumir(filas, rondas):
    out = []
    for nombre in COLORES:
        por_semilla = {}
        for f in filas:
            if f["politica"] == nombre:
                por_semilla.setdefault(f["semilla"], []).append(f)
        reg = [sum(x["regret"] for x in v) for v in por_semilla.values()]
        tiempo = [sum(x["t_ronda"] for x in v) for v in por_semilla.values()]
        fallos = [sum(x["fallo"] for x in v) for v in por_semilla.values()]
        optimo = [np.mean([x["elegido"] == x["optimo"] for x in v]) for v in por_semilla.values()]
        cambios = [sum(a["elegido"] != b["elegido"] for a, b in zip(v, v[1:])) for v in por_semilla.values()]
        out.append({"politica": nombre, "semillas": len(reg), "rondas": rondas,
                    "regret_media": np.mean(reg), "regret_std": np.std(reg),
                    "tiempo_total_s_media": np.mean(tiempo), "tiempo_total_s_std": np.std(tiempo),
                    "fallos_agregador_media": np.mean(fallos), "pct_optimo": 100 * np.mean(optimo),
                    "cambios_agregador_media": np.mean(cambios)})
    return out


def escribir_csv(ruta, filas):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        for fila in filas:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else
                            json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in fila.items()})


# ---------------------------------------------------------------- graficos
def _ejes(ax, titulo, xlabel, ylabel):
    ax.set_title(titulo, loc="left", color=TXT, fontsize=12)
    ax.set_xlabel(xlabel, color=TXT2)
    ax.set_ylabel(ylabel, color=TXT2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#bdbdbd")
    ax.tick_params(colors=TXT2)


def _eventos(ax, info):
    ax.axvline(info["ronda_cambio"], color="#9c9c9c", linestyle="--", linewidth=1)
    ax.axvspan(info["ronda_caida"], info["ronda_vuelta"] - 0.5, color="#efefef", zorder=0)
    ax.annotate("cambio de red", xy=(info["ronda_cambio"], 0), xycoords=("data", "axes fraction"),
                xytext=(3, 3), textcoords="offset points", color=TXT2, fontsize=8)
    ax.annotate("peer caido", xy=(info["ronda_caida"], 1), xycoords=("data", "axes fraction"),
                xytext=(3, -10), textcoords="offset points", color=TXT2, fontsize=8)


def _curva_acumulada(filas, rondas, campo, ruta, titulo, ylabel, info):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    x = np.arange(1, rondas + 1)
    for nombre, color in COLORES.items():
        semillas = sorted({f["semilla"] for f in filas if f["politica"] == nombre})
        M = np.array([np.cumsum([f[campo] for f in filas if f["politica"] == nombre and f["semilla"] == s])
                      for s in semillas])
        m, sd = M.mean(0), M.std(0)
        ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.15, linewidth=0)
        ax.plot(x, m, color=color, linewidth=2, label=nombre)
    _ejes(ax, titulo, "ronda", ylabel)
    ax.set_xlim(1, rondas)
    _eventos(ax, info)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=TXT)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def _elecciones(filas, rondas, ruta, info):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = [f for f in filas if f["politica"] == "D-UCB (agente)" and f["semilla"] == 0]
    peers = sorted({f["elegido"] for f in v} | {f["optimo"] for f in v})
    y = {p: i for i, p in enumerate(peers)}
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.step([f["ronda"] for f in v], [y[f["optimo"]] for f in v], where="mid", color="#9c9c9c",
            linewidth=2, label="mejor peer (oraculo)")
    ok = [f for f in v if f["elegido"] == f["optimo"]]
    no = [f for f in v if f["elegido"] != f["optimo"]]
    ax.scatter([f["ronda"] for f in ok], [y[f["elegido"]] for f in ok], s=70, color=COLORES["D-UCB (agente)"],
               edgecolors="white", linewidths=1.5, zorder=3, label="elegido = mejor")
    ax.scatter([f["ronda"] for f in no], [y[f["elegido"]] for f in no], s=36, facecolors="white",
               edgecolors=COLORES["D-UCB (agente)"], linewidths=1.5, zorder=3, label="elegido (explora / se equivoca)")
    fallos = [f for f in v if f["fallo"]]
    ax.scatter([f["ronda"] for f in fallos], [y[f["elegido"]] for f in fallos], marker="x", s=40, color=TXT,
               zorder=4, label="el agregador fallo")
    ax.set_yticks(range(len(peers)), peers)
    _ejes(ax, "Agregador elegido por el agente D-UCB (semilla 0)", "ronda", "peer")
    _eventos(ax, info)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4,
              labelcolor=TXT)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--peers", type=int, default=10)
    ap.add_argument("--rondas", type=int, default=50)
    ap.add_argument("--semillas", type=int, default=20)
    ap.add_argument("--c", type=float, default=C_DEFECTO)
    ap.add_argument("--gamma", type=float, default=GAMMA_DEFECTO)
    ap.add_argument("--beta", type=float, default=0.0,
                    help=f"peso de la equidad en la recompensa (0 = desactivada; sugerido {BETA_DEFECTO})")
    ap.add_argument("--out", default=os.path.join(_BASE, "results", "politicas"))
    args = ap.parse_args(argv)

    filas, traza, info = correr(args.peers, args.rondas, args.semillas, args.c, args.gamma, args.beta)
    os.makedirs(os.path.join(args.out, "plots"), exist_ok=True)
    resumen = resumir(filas, args.rondas)
    escribir_csv(os.path.join(args.out, "resumen.csv"), resumen)
    escribir_csv(os.path.join(args.out, "por_ronda.csv"), filas)
    escribir_csv(os.path.join(args.out, "policy_trace.csv"), traza)
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(args), "escenario_semilla0": info}, f, indent=2)
    try:
        p = os.path.join(args.out, "plots")
        _curva_acumulada(filas, args.rondas, "regret", os.path.join(p, "regret_acumulado.png"),
                         "Regret acumulado (media ± 1 desv. entre semillas)", "regret acumulado", info)
        _curva_acumulada(filas, args.rondas, "t_ronda", os.path.join(p, "tiempo_acumulado.png"),
                         "Tiempo de comunicacion acumulado (simulado)", "segundos", info)
        _elecciones(filas, args.rondas, os.path.join(p, "elecciones_ducb.png"), info)
    except ImportError:
        print("matplotlib no instalado: se omiten los graficos")

    print(f"{args.peers} peers, {args.rondas} rondas, {args.semillas} semillas, c={args.c}, "
          f"gamma={args.gamma}, beta={args.beta}")
    print(f"{'politica':<20}{'regret':>16}{'tiempo total (s)':>20}{'fallos':>8}{'% optimo':>10}{'cambios':>9}")
    for r in resumen:
        print(f"{r['politica']:<20}{r['regret_media']:>9.2f} +- {r['regret_std']:<4.2f}"
              f"{r['tiempo_total_s_media']:>12.1f} +- {r['tiempo_total_s_std']:<5.1f}"
              f"{r['fallos_agregador_media']:>8.1f}{r['pct_optimo']:>9.0f}%{r['cambios_agregador_media']:>9.1f}")
    print(f"Resultados en {args.out}")


if __name__ == "__main__":
    main()
