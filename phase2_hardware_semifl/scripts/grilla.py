"""
GRILLA DE EXPERIMENTOS del FL semidescentralizado (simulacion local, mismo codigo que en las PCs):

    dataset x metodo de agregacion x politica de seleccion x distribucion x semilla

    python -m scripts.grilla                                   # grilla completa (108 configs x 1 semilla)
    python -m scripts.grilla --datasets bank --seeds 1 2 3     # repartir por dataset entre integrantes
    python -m scripts.grilla --rapida                          # 10 rondas, 1 dataset: para probar
    python -m scripts.grilla --solo-graficos                   # rehace resumen y graficas del CSV

Cada corrida usa --heterogeneo (anchos de banda simulados con la semilla), porque sin eso todas
las politicas son iguales en comunicacion. El rango se escala con el tamano del modelo para que
AG News (~44 KB por mensaje) no tarde 30 veces mas que los tabulares. La tasa de aprendizaje es
la recomendada de cada dataset (common/datasets.LR_RECOMENDADO). Para el barrido de alpha se usa
min_js = 0 y se REPORTA la heterogeneidad (js_media) en lugar de exigirla.

Reanudable: las corridas ya presentes en resultados.csv se saltan. Salida en results/grilla/:
  resultados.csv   una fila por corrida (metricas finales, comunicacion, handoffs, recompensa)
  resumen.csv      media y desviacion por (dataset, metodo, politica, distribucion)
  plots/           F1 vs alpha por metodo, tiempo y bytes por politica, handoffs de FedAvgM
  runs/<id>/       la salida completa de cada corrida (CSV por ronda, eventos, policy_trace)
"""
import argparse
import contextlib
import csv
import io
import json
import logging
import os
import sys
import time

import numpy as np

from common import datasets, fl_config, reporting
from scripts.run_semi_local import simular_semi

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMPOS = ["id", "dataset", "method", "policy", "scheme", "alpha", "seed", "n_clients", "rounds",
          "rounds_completed", "rounds_failed", "aborted", "final_test_accuracy", "final_test_f1_macro",
          "final_test_auc_macro", "final_test_loss", "total_time_s", "mean_round_time_s", "bytes_data_total",
          "bytes_control_total", "bytes_handoff_total", "aggregator_changes", "total_reward", "js_media",
          "handoffs", "aggregator_counts", "wall_s", "run_dir"]
BW_BASE = (0.1, 10.0)          # Mbps para modelos de ~1.5 KB (tabulares)


def distribuciones(alphas, con_iid=True):
    return ([("iid", None)] if con_iid else []) + [("noniid", a) for a in alphas]


def id_corrida(d, m, p, esq, a, s):
    return f"{d}_{m}_{p}_{esq}{'' if a is None else a}_s{s}"


def leer(ruta):
    if not os.path.exists(ruta):
        return []
    with open(ruta, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def escala_bw(ds):
    """Escala el ancho de banda con el tamano del modelo (bytes por mensaje ~ 5.5 B por parametro)."""
    params = ds.n_features * (1 if ds.n_classes <= 2 else ds.n_classes)
    return max(1.0, params * 5.5 / 1500.0)


def correr(args):
    os.makedirs(args.out, exist_ok=True)
    ruta = os.path.join(args.out, "resultados.csv")
    hechas = {f["id"] for f in leer(ruta)}
    nuevo = not os.path.exists(ruta)
    f = open(ruta, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=CAMPOS, extrasaction="ignore")
    if nuevo:
        w.writeheader()
    plan = [(d, m, p, esq, a, s) for d in args.datasets for s in args.seeds for esq, a in
            distribuciones(args.alphas, not args.sin_iid) for m in args.methods for p in args.policies]
    pendientes = [c for c in plan if id_corrida(*c) not in hechas]
    print(f"{len(plan)} corridas en la grilla, {len(plan) - len(pendientes)} ya hechas, {len(pendientes)} pendientes")
    logging.getLogger().setLevel(logging.ERROR)
    cache, t_ini = {}, time.time()
    try:
        for i, (d, m, p, esq, a, s) in enumerate(pendientes, 1):
            rid = id_corrida(d, m, p, esq, a, s)
            if (d, s) not in cache:
                cache.clear()                                     # un dataset en memoria a la vez
                cache[(d, s)] = datasets.cargar(d, seed=s, hash_dim=args.hash_dim, max_rows=args.max_rows)
            ds = cache[(d, s)]
            cfg = fl_config.cargar(
                dataset=d, method=m, policy=p, scheme=esq, alpha=a if a is not None else 0.3, seed=s,
                n_clients=args.n_clients, min_clients=max(2, args.n_clients // 2), rounds=args.rounds,
                local_epochs=args.local_epochs, lr=args.lr or datasets.LR_RECOMENDADO[d], mu=args.mu,
                server_momentum=args.server_momentum, momentum_handoff=args.momentum_handoff,
                hash_dim=args.hash_dim, max_rows=args.max_rows, min_js=0.0, round_timeout=args.round_timeout,
                connect_timeout=60, partition_timeout=60, round_retries=3, retry_interval=0.5,
                results_dir=os.path.join(args.out, "runs"), run_name=rid, log_level="ERROR")
            esc = escala_bw(ds)
            t0 = time.time()
            try:
                with contextlib.redirect_stdout(io.StringIO()):     # los nodos imprimen cada sesion segura
                    res, out, _ = simular_semi(cfg, heterogeneo=not args.sin_heterogeneo, graficos=False,
                                               dataset=ds, bw_rango=(BW_BASE[0] * esc, BW_BASE[1] * esc))
            except Exception as e:                               # una corrida rota no detiene la grilla
                print(f"[X] {rid}: {e}")
                continue
            fila = {**{k: res.get(k) for k in CAMPOS if k in res}, "id": rid, "dataset": d, "method": m, "policy": p,
                    "scheme": esq, "alpha": a if a is not None else "", "seed": s, "n_clients": args.n_clients,
                    "rounds": args.rounds, "js_media": (res.get("partition_het") or {}).get("js_media"),
                    "handoffs": json.dumps(res.get("handoffs", {})),
                    "aggregator_counts": json.dumps(res.get("aggregator_counts", {})),
                    "wall_s": round(time.time() - t0, 2), "run_dir": os.path.relpath(out, args.out)}
            w.writerow(fila)
            f.flush()
            eta = (time.time() - t_ini) / i * (len(pendientes) - i)
            print(f"[{i}/{len(pendientes)}] {rid}: acc {fila['final_test_accuracy']:.4f} "
                  f"F1 {fila['final_test_f1_macro']:.4f} | {fila['total_time_s']:.1f} s simulados | "
                  f"faltan ~{eta / 60:.0f} min")
    finally:
        f.close()


# ----------------------------------------------------------------------------- resumen y graficas
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def resumir(out):
    filas = leer(os.path.join(out, "resultados.csv"))
    if not filas:
        print("no hay resultados todavia")
        return []
    grupos = {}
    for f in filas:
        clave = (f["dataset"], f["method"], f["policy"], f["scheme"], f["alpha"])
        grupos.setdefault(clave, []).append(f)
    resumen = []
    for (d, m, p, esq, a), fs in sorted(grupos.items()):
        r = {"dataset": d, "method": m, "policy": p, "scheme": esq, "alpha": a, "n_seeds": len(fs)}
        for c in ("final_test_accuracy", "final_test_f1_macro", "final_test_auc_macro", "total_time_s",
                  "bytes_data_total", "bytes_handoff_total", "aggregator_changes", "rounds_failed", "js_media"):
            v = np.array([_num(f[c]) for f in fs])
            r[c + "_mean"], r[c + "_std"] = float(np.nanmean(v)), float(np.nanstd(v))
        resumen.append(r)
    with open(os.path.join(out, "resumen.csv"), "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=list(resumen[0]))
        w.writeheader()
        w.writerows(resumen)
    try:
        graficos(filas, out)
    except Exception as e:
        print(f"[!] no se pudieron generar los graficos: {e}")
    print(f"resumen.csv y plots/ en {out}")
    return resumen


def graficos(filas, out):
    plt = reporting._plt()
    for d in sorted({f["dataset"] for f in filas}):
        fd = [f for f in filas if f["dataset"] == d]
        # 1) F1 vs alpha por metodo (promedio entre politicas y semillas). IID a la derecha.
        xs = sorted({_num(f["alpha"]) for f in fd if f["scheme"] == "noniid"})
        etiquetas = [str(x) for x in xs] + (["IID"] if any(f["scheme"] == "iid" for f in fd) else [])
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
        for campo, ax in zip(("final_test_f1_macro", "final_test_accuracy"), axs):
            for m in sorted({f["method"] for f in fd}):
                ys = [np.nanmean([_num(f[campo]) for f in fd if f["method"] == m and f["scheme"] == "noniid"
                                  and _num(f["alpha"]) == x]) for x in xs]
                if "IID" in etiquetas:
                    ys.append(np.nanmean([_num(f[campo]) for f in fd if f["method"] == m and f["scheme"] == "iid"]))
                ax.plot(range(len(ys)), ys, marker="o", label=m)
            ax.set_xticks(range(len(etiquetas)), etiquetas)
            ax.set(xlabel="alpha de Dirichlet (menor = mas no IID)", ylabel=campo, title=f"{d}: {campo}")
            ax.legend(frameon=False)
        reporting._guardar(fig, os.path.join(out, "plots", f"{d}_f1_vs_alpha.png"))
        # 2) comunicacion por politica: tiempo simulado total y cambios de agregador
        pols = sorted({f["policy"] for f in fd})
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
        for campo, ax in zip(("total_time_s", "aggregator_changes"), axs):
            ax.bar(pols, [np.nanmean([_num(f[campo]) for f in fd if f["policy"] == p]) for p in pols],
                   yerr=[np.nanstd([_num(f[campo]) for f in fd if f["policy"] == p]) for p in pols],
                   color="#2a6fbb", capsize=4)
            ax.set(ylabel=campo, title=f"{d}: {campo} por politica")
        reporting._guardar(fig, os.path.join(out, "plots", f"{d}_politicas.png"))
        # 3) bytes del plano de datos por metodo (el handoff de FedAvgM aparece aparte)
        mets = sorted({f["method"] for f in fd})
        datos = [np.nanmean([_num(f["bytes_data_total"]) - _num(f["bytes_handoff_total"]) for f in fd
                             if f["method"] == m]) / 1e3 for m in mets]
        hand = [np.nanmean([_num(f["bytes_handoff_total"]) for f in fd if f["method"] == m]) / 1e3 for m in mets]
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.bar(mets, datos, label="updates + global + handshake", color="#2a6fbb")
        ax.bar(mets, hand, bottom=datos, label="state_handoff (FedAvgM)", color="#e08a2c")
        ax.set(ylabel="KB por corrida (plano de datos)", title=f"{d}: comunicacion por metodo")
        ax.legend(frameon=False, fontsize=8)
        reporting._guardar(fig, os.path.join(out, "plots", f"{d}_bytes_por_metodo.png"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["bank", "diabetes", "agnews"], choices=datasets.NOMBRES)
    ap.add_argument("--methods", nargs="+", default=["fedavg", "fedprox", "fedavgm"], choices=fl_config.METODOS)
    ap.add_argument("--policies", nargs="+", default=["rr", "lottery", "bandit"], choices=fl_config.POLITICAS)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.5, 1.0])
    ap.add_argument("--sin-iid", action="store_true", help="no incluir el escenario IID")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--n-clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None, help="por defecto, la recomendada de cada dataset")
    ap.add_argument("--mu", type=float, default=0.01)
    ap.add_argument("--server-momentum", type=float, default=0.9)
    ap.add_argument("--momentum-handoff", default="transfer", choices=fl_config.HANDOFF)
    ap.add_argument("--hash-dim", type=int, default=datasets.HASH_DIM)
    ap.add_argument("--max-rows", type=int, default=datasets.MAX_ROWS_AGNEWS)
    ap.add_argument("--round-timeout", type=float, default=20.0)
    ap.add_argument("--sin-heterogeneo", action="store_true", help="red ideal (todas las politicas iguales)")
    ap.add_argument("--rapida", action="store_true", help="10 rondas y solo bank: para probar el flujo")
    ap.add_argument("--solo-graficos", action="store_true")
    ap.add_argument("--out", default=os.path.join(_BASE, "results", "grilla"))
    args = ap.parse_args(argv)
    if args.rapida:
        args.rounds, args.datasets = 10, ["bank"]
    if not args.solo_graficos:
        correr(args)
    resumir(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
