"""
Tabla comparativa de corridas del FL SEMIDESCENTRALIZADO (metricas predictivas y de comunicacion)
a partir de results/<run>/summary.json. Escribe results/tabla_semi.csv y la imprime.

    python -m scripts.tabla_semi                         # todas las corridas semi en results/
    python -m scripts.tabla_semi pc_rr pc_lottery pc_bandit
"""
import argparse
import csv
import json
import os
import sys

from master_edge.experimento import _BASE

COLUMNAS = [
    ("run", "run"), ("policy", "politica"), ("dataset", "dataset"), ("method", "metodo"), ("scheme", "esquema"),
    ("alpha", "alpha"), ("rounds_completed", "rondas_ok"), ("rounds_failed", "rondas_fallidas"),
    ("final_test_accuracy", "acc_test"), ("final_test_f1_macro", "f1_macro"), ("final_test_auc_macro", "auc"),
    ("total_time_s", "tiempo_total_s"), ("mean_round_time_s", "tiempo_medio_ronda_s"),
    ("bytes_data_total", "bytes_datos"), ("bytes_control_total", "bytes_control"),
    ("aggregator_changes", "cambios_agregador"), ("aggregator_counts", "veces_agregador"),
    ("total_reward", "recompensa_total"), ("took_over_at_round", "respaldo_desde_ronda"), ("aborted", "abortado"),
]


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}"
    if isinstance(v, dict):
        return " ".join(f"{k}:{x}" for k, x in v.items())
    return "" if v is None else str(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="nombres de carpeta en results/ (vacio = todas las semi)")
    ap.add_argument("--results", default=os.path.join(_BASE, "results"))
    ap.add_argument("--salida", default=None)
    args = ap.parse_args(argv)
    nombres = args.runs or sorted(os.listdir(args.results))
    filas = []
    for n in nombres:
        ruta = os.path.join(args.results, n, "summary.json")
        if not os.path.exists(ruta):
            if args.runs:
                print(f"[AVISO] {n}: no hay summary.json")
            continue
        with open(ruta, encoding="utf-8") as f:
            s = json.load(f)
        if s.get("architecture") != "semidecentralized":
            continue
        s.setdefault("run", n)
        filas.append({col: _fmt(s.get(k)) for k, col in COLUMNAS})
    if not filas:
        sys.exit("[X] no hay corridas semidescentralizadas con summary.json")
    salida = args.salida or os.path.join(args.results, "tabla_semi.csv")
    with open(salida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[c for _, c in COLUMNAS])
        w.writeheader()
        w.writerows(filas)
    corto = ["run", "politica", "esquema", "alpha", "rondas_ok", "acc_test", "f1_macro", "tiempo_medio_ronda_s",
             "bytes_datos", "cambios_agregador"]
    anchos = {c: max(len(c), *(len(fi[c]) for fi in filas)) for c in corto}
    print("  ".join(c.ljust(anchos[c]) for c in corto))
    for fi in filas:
        print("  ".join(fi[c].ljust(anchos[c]) for c in corto))
    print(f"\nTabla completa en {salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
