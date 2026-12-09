"""
SIMULACION LOCAL del FL SEMIDESCENTRALIZADO: orquestador + N peers como hilos de un mismo
proceso, sockets reales en 127.0.0.1 (un puerto por peer), claves temporales en malla. Usa
el mismo codigo que la ejecucion en varias PCs (Orquestador, Peer, NodoMalla), pero NO
demuestra la comunicacion entre computadoras fisicas.

    python -m scripts.run_semi_local --policy bandit --n-clients 5 --rounds 20
    python -m scripts.run_semi_local --policy rr --scheme noniid --alpha 0.3
    python -m scripts.run_semi_local --policy bandit --heterogeneo --degradar 10
    python -m scripts.run_semi_local --policy bandit --fallo-agregador 5
    python -m scripts.run_semi_local --dataset bank --method fedprox --mu 0.01 --scheme noniid --alpha 0.1
    python -m scripts.run_semi_local --dataset diabetes --method fedavgm --policy rr --heterogeneo

--heterogeneo   cada peer recibe un ancho de banda simulado (0.1-10 Mbps, log-uniforme, con semilla).
                Rango bajo a proposito: el modelo de Adult ocupa ~0.6 KB por mensaje y con enlaces
                rapidos daria igual quien agregue.
--degradar R    desde la ronda R el peer mas rapido pasa a bw/40 (requiere --heterogeneo)
--fallo-agregador R  el agregador de la ronda R se cae (no agrega ni reporta) una vez
--caida-orquestador R  se lanza un orquestador de RESPALDO (MASTER2) y el primario "muere" justo
                despues de enviar el round_plan de la ronda R; el respaldo toma el control.
                Resultados del respaldo en results/<run>_respaldo/.
"""
import copy
import argparse
import logging
import os
import sys
import tempfile
import threading

import numpy as np

from common import config, data, datasets, fl_config, reporting
from common.simulacion import claves_temporales, puerto_libre
from master_edge.run_orquestador import ejecutar_orquestador
from worker_node.peer import Peer, fallo_una_vez


def simular_semi(cfg, csv=None, heterogeneo=False, degradar=None, fallo_agregador=None,
                 graficos=True, dataset=None, bw_rango=(0.1, 10.0), al_preparar=None, caida_orquestador=None,
                 failover_s=2.0, estado_dir=None, peers_auto=False):
    """
    Devuelve (resumen, directorio_de_resultados, anchos_de_banda).
    Con caida_orquestador=R devuelve el resumen y el directorio del RESPALDO; el del primario queda
    en resumen["primary"].
    """
    ids = [f"PEER_{i + 1}" for i in range(cfg.n_clients)]
    ds = dataset or datasets.cargar(cfg.dataset, csv, cfg.val_frac, cfg.test_frac, cfg.seed, cfg.hash_dim,
                                    cfg.max_rows)
    rng = np.random.default_rng(cfg.seed)
    lo, hi = bw_rango                        # Mbps; con modelos grandes (AG News) conviene escalarlo
    bw = ({p: float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) for p in ids} if heterogeneo else {})
    rapido = max(bw, key=bw.get) if bw else None
    if al_preparar:                          # p. ej. el dashboard, para mostrar la red simulada
        al_preparar({"bw_mbps": dict(bw), "degradado": rapido if degradar else None, "desde_ronda": degradar})
    fallo = fallo_una_vez(fallo_agregador) if fallo_agregador else None
    peers, hilos, handlers = [], [], []

    def ancho(p):
        if not bw:
            return None
        return lambda r: bw[p] / 40 if (degradar and p == rapido and r >= degradar) else bw[p]

    with tempfile.TemporaryDirectory() as keydir:
        claves_temporales(keydir, [config.MASTER_ID, "MASTER2"] + ids)
        port = puerto_libre()
        port_r = puerto_libre() if caida_orquestador else None
        respaldo = {}

        def correr_respaldo():
            cfg_r = copy.copy(cfg)
            cfg_r.run_name = f"{cfg.nombre}_respaldo"
            try:
                respaldo["res"] = ejecutar_orquestador(cfg_r, keydir, port_r, csv, graficos=graficos,
                                                       bind_host="127.0.0.1", dataset=ds, mi_id="MASTER2",
                                                       respaldo_de=("127.0.0.1", port), failover_s=failover_s)
            except Exception as e:                      # se informa abajo
                respaldo["error"] = e
        hilo_r = threading.Thread(target=correr_respaldo, daemon=True, name="MASTER2") if caida_orquestador else None

        def lanzar(orq):
            if hilo_r:
                hilo_r.start()
            for p in ids:
                h = reporting.configurar_logging(os.path.join(orq.out, "logs", f"{p}.log"), cfg.log_level,
                                                 f"peer.{p}", consola=False)
                handlers.append((f"peer.{p}", h))
                # peers_auto: el peer no trae dataset, lo carga con la config que le manda el orquestador
                peer = Peer(p, "127.0.0.1", port, puerto_libre(), "127.0.0.1", keydir,
                            dataset=None if peers_auto else ds, dataset_name="auto" if peers_auto else cfg.dataset,
                            csv=csv,
                            reconnect_s=0.5, bind_host="127.0.0.1", sim_bw_mbps=ancho(p), sim_fallo_agregando=fallo,
                            respaldo=("MASTER2", "127.0.0.1", port_r) if port_r else None, estado_dir=estado_dir)
                peers.append(peer)
                peer.start()
                t = threading.Thread(target=peer.run, daemon=True, name=p)
                hilos.append(t)
                t.start()

        try:
            resumen, out = ejecutar_orquestador(cfg, keydir, port, csv, tras_arrancar=lanzar, graficos=graficos,
                                                bind_host="127.0.0.1", dataset=ds, sim_caida_ronda=caida_orquestador)
            if not hilo_r:
                return resumen, out, bw
            hilo_r.join()
            if "error" in respaldo:
                raise respaldo["error"]
            res_r, out_r = respaldo["res"]
            res_r["primary"] = {"out": out, "rounds_completed": resumen["rounds_completed"],
                                "aborted": resumen["aborted"]}
            return res_r, out_r, bw
        finally:
            for p in peers:
                p.stop()
            for t in hilos:
                t.join(timeout=3)
            for nombre, h in handlers:
                h.close()
                logging.getLogger(nombre).removeHandler(h)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    fl_config.agregar_argumentos(ap)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--heterogeneo", action="store_true")
    ap.add_argument("--degradar", type=int, default=None)
    ap.add_argument("--fallo-agregador", type=int, default=None)
    ap.add_argument("--caida-orquestador", type=int, default=None)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    sufijo = "_".join(x for x in (args.dataset if args.dataset not in (None, "adult") else "",
                                   args.method if args.method not in (None, "fedavg") else "") if x)
    extra = {} if args.run_name else {"run_name": f"semi_{sufijo + '_' if sufijo else ''}{args.policy or 'rr'}"}
    try:
        cfg = fl_config.desde_args(args, **extra)
    except ValueError as e:
        sys.exit(f"[CONFIG] {e}")
    resumen, out, bw = simular_semi(cfg, args.csv, args.heterogeneo, args.degradar, args.fallo_agregador,
                                    not args.no_plots, caida_orquestador=args.caida_orquestador)
    if bw:
        print("ancho de banda simulado (Mbps): " + ", ".join(f"{k}={v:.1f}" for k, v in bw.items()))
    print(f"\nResultados en {out}")
    for k in ("dataset", "method", "rounds_completed", "rounds_failed", "final_test_accuracy", "final_test_f1_macro",
              "final_test_auc_macro", "handoffs", "bytes_handoff_total",
              "aggregator_counts", "aggregator_changes", "bytes_data_total", "bytes_control_total",
              "total_time_s", "aborted", "took_over_at_round", "primary"):
        if k in resumen:
            print(f"  {k}: {resumen[k]}")
    return 1 if resumen["aborted"] else 0


if __name__ == "__main__":
    sys.exit(main())
