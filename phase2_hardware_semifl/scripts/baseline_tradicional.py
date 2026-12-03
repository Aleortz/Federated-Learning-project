"""
APRENDIZAJE TRADICIONAL (centralizado): la linea base del examen. El mismo modelo (logistica o
softmax), el mismo preprocesamiento y los mismos splits que el FL, pero entrenado con TODO el
conjunto de entrenamiento en un solo lugar.

    python -m scripts.baseline_tradicional                         # bank, diabetes y agnews
    python -m scripts.baseline_tradicional --datasets bank --epochs 30 --seeds 1 2 3

Epocas por defecto = 30 = rondas (30) x epocas locales (1) del FL: cada muestra se ve el mismo
numero de veces que en la federacion, asi la comparacion es justa.

Salida en results/baseline_tradicional/:
  curvas.csv     por dataset, semilla y epoca: perdida y metricas en validacion y test
  resumen.csv    por dataset: metricas finales en test (media y desviacion entre semillas)
  plots/         accuracy y F1 en test por epoca
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

from common import datasets, reporting
from common.model import crear_modelo

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMPOS = ["dataset", "seed", "epoch", "lr", "train_loss", "val_accuracy", "val_f1_macro", "test_loss",
          "test_accuracy", "test_precision_macro", "test_recall_macro", "test_f1_macro", "test_auc_macro", "time_s"]


def entrenar(nombre, seed, epochs, lr, batch_size=64, l2=1e-4, ds=None):
    ds = ds or datasets.cargar(nombre, seed=seed)
    Xtr, ytr = ds.subset(ds.train_idx)
    Xva, yva = ds.subset(ds.val_idx)
    Xte, yte = ds.subset(ds.test_idx)
    m = crear_modelo(ds.n_features, ds.n_classes)
    filas, t0 = [], time.time()
    for ep in range(1, epochs + 1):
        loss = m.entrenar(Xtr, ytr, 1, batch_size, lr, l2, seed=seed * 1000 + ep)
        v, t = m.evaluar(Xva, yva, l2), m.evaluar(Xte, yte, l2)
        filas.append(dict(dataset=nombre, seed=seed, epoch=ep, lr=lr, train_loss=loss, val_accuracy=v["accuracy"],
                          val_f1_macro=v["f1_macro"], test_loss=t["loss"], test_accuracy=t["accuracy"],
                          test_precision_macro=t["precision_macro"], test_recall_macro=t["recall_macro"],
                          test_f1_macro=t["f1_macro"], test_auc_macro=t["auc_macro"], time_s=time.time() - t0))
    return filas


def graficos(curvas, out):
    plt = reporting._plt()
    for nombre in sorted({f["dataset"] for f in curvas}):
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
        for campo, ax in zip(("test_accuracy", "test_f1_macro"), axs):
            for seed in sorted({f["seed"] for f in curvas if f["dataset"] == nombre}):
                fs = [f for f in curvas if f["dataset"] == nombre and f["seed"] == seed]
                ax.plot([f["epoch"] for f in fs], [f[campo] for f in fs], label=f"seed {seed}")
            ax.set(xlabel="epoca", ylabel=campo, title=f"{nombre}: {campo} (centralizado)")
            ax.legend(frameon=False, fontsize=8)
        reporting._guardar(fig, os.path.join(out, "plots", f"{nombre}_tradicional.png"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["bank", "diabetes", "agnews"], choices=datasets.NOMBRES)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--lr", type=float, default=None, help="por defecto, la recomendada de cada dataset")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--out", default=os.path.join(_BASE, "results", "baseline_tradicional"))
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    curvas, resumen = [], []
    for nombre in args.datasets:
        lr = args.lr or datasets.LR_RECOMENDADO[nombre]
        finales = []
        for seed in args.seeds:
            try:
                fs = entrenar(nombre, seed, args.epochs, lr, args.batch_size, args.l2)
            except datasets.DatasetError as e:
                print(f"[!] {nombre}: {e}")
                break
            curvas += fs
            finales.append(fs[-1])
            print(f"{nombre:9s} seed {seed}: acc {fs[-1]['test_accuracy']:.4f}  F1 {fs[-1]['test_f1_macro']:.4f}  "
                  f"AUC {fs[-1]['test_auc_macro']:.4f}  ({fs[-1]['time_s']:.1f} s)")
        if finales:
            fila = {"dataset": nombre, "seeds": len(finales), "epochs": args.epochs, "lr": lr}
            for c in ("test_accuracy", "test_f1_macro", "test_auc_macro", "test_loss"):
                vals = [f[c] for f in finales]
                fila[c + "_mean"], fila[c + "_std"] = float(np.mean(vals)), float(np.std(vals))
            resumen.append(fila)

    with open(os.path.join(args.out, "curvas.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        w.writerows(curvas)
    if resumen:
        with open(os.path.join(args.out, "resumen.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(resumen[0]))
            w.writeheader()
            w.writerows(resumen)
        try:
            graficos(curvas, args.out)
        except Exception as e:                           # sin matplotlib: los CSV ya estan
            print(f"[!] no se pudieron generar los graficos: {e}")
    print(f"\nResultados en {args.out}")
    return 0 if resumen else 1


if __name__ == "__main__":
    sys.exit(main())
