"""
Orquestador del FL SEMIDESCENTRALIZADO (en la PC de Bryan). No agrega: elige el agregador
de cada ronda con la politica y evalua el modelo global en el test.

    python -m master_edge.run_orquestador --n-clients 5 --policy bandit --rounds 30
    python -m master_edge.run_orquestador --n-clients 5 --policy rr --scheme noniid --alpha 0.3
    python -m master_edge.run_orquestador --n-clients 5 --dataset bank --method fedprox --mu 0.01 --policy bandit
    python -m master_edge.run_orquestador --n-clients 5 --dataset agnews --lr 1.0 --method fedavgm --momentum-handoff transfer

(desde phase2_hardware_semifl/). Cada peer corre `python -m worker_node.run_peer` en su PC.
Requiere claves en MALLA (todos los nodos conocen la publica de todos, incluido MASTER) y TCP
abierto en todas las PCs. Resultados en results/<run-name>/.
"""
import argparse
import logging
import os
import sys

from common import config, data, datasets, fl_config, particion, reporting
from master_edge.experimento import preparar_particion, ruta_resultados

log = logging.getLogger("master")


def ejecutar_orquestador(cfg, keydir=config.KEYDIR, port=config.PORT, csv=None, tras_arrancar=None,
                         graficos=True, bind_host="0.0.0.0", dataset=None):
    """Experimento semidescentralizado completo. Devuelve (resumen, directorio_de_resultados)."""
    from master_edge.orquestador import Orquestador
    cfg.validar()
    out = reporting.preparar_directorio(ruta_resultados(cfg), cfg.nombre)
    h = reporting.configurar_logging(os.path.join(out, "logs", "orquestador.log"), cfg.log_level, "master")
    ds = dataset or datasets.cargar(cfg.dataset, csv, cfg.val_frac, cfg.test_frac, cfg.seed, cfg.hash_dim,
                                    cfg.max_rows)
    manifiesto, ruta_part = preparar_particion(cfg, ds, ruta_resultados(cfg))
    het = particion.guardar_estadisticas_csv(manifiesto, os.path.join(out, "partition_statistics.csv"))
    reporting.escribir_config(out, cfg, architecture="semidecentralized", data_fingerprint=ds.huella(),
                              partition_file=os.path.basename(ruta_part), partition_het=het,
                              n_train=len(ds.train_idx), n_val=len(ds.val_idx), n_test=len(ds.test_idx),
                              n_features=ds.n_features, class_names=list(ds.clases), dataset=cfg.dataset)
    evaluacion = (*ds.subset(ds.val_idx), *ds.subset(ds.test_idx))
    huella, n_classes = ds.huella(), ds.n_classes
    del ds                                       # el orquestador no conserva datos de entrenamiento
    orq = Orquestador(cfg, evaluacion, manifiesto, out, keydir, port, huella, bind_host=bind_host, n_classes=n_classes)
    try:
        orq.start()
        if tras_arrancar:
            tras_arrancar(orq)
        resumen = orq.ejecutar()
    finally:
        orq.stop()
        logging.getLogger("master").removeHandler(h)
    resumen["partition_het"] = het
    reporting.guardar_json(resumen, os.path.join(out, "summary.json"))
    if graficos:
        try:
            reporting.graficos_experimento(out, cfg.nombre)
        except Exception as e:
            log.error("no se pudieron generar los graficos: %s", e)
    return resumen, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    fl_config.agregar_argumentos(ap)
    ap.add_argument("--port", type=int, default=config.PORT, help="puerto TCP del orquestador")
    ap.add_argument("--keydir", default=config.KEYDIR)
    ap.add_argument("--csv", default=None, help="ruta del CSV (por defecto data/<archivo de --dataset>)")
    args = ap.parse_args(argv)
    try:
        cfg = fl_config.desde_args(args)
    except ValueError as e:
        sys.exit(f"[CONFIG] {e}")
    try:
        resumen, out = ejecutar_orquestador(cfg, args.keydir, args.port, args.csv)
    except (OSError, ValueError, data.DatasetError, TimeoutError, RuntimeError) as e:
        sys.exit(f"[X] {e}")
    print(f"\nResultados en {out}")
    print({k: resumen[k] for k in ("dataset", "method", "rounds_completed", "rounds_failed", "final_test_accuracy",
                                    "final_test_f1_macro",
                                    "aggregator_counts", "bytes_data_total", "total_time_s", "aborted")})
    return 1 if resumen["aborted"] else 0


if __name__ == "__main__":
    sys.exit(main())
