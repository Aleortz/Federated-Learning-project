"""
Peer del FL SEMIDESCENTRALIZADO (cada PC). Entrena con sus datos y, cuando la politica lo
elige, es el agregador de la ronda.

    python -m worker_node.run_peer --id ERICK --master 192.168.1.50
    python -m worker_node.run_peer --id ERICK --master 192.168.1.50 --dataset bank     # mismo --dataset que el orquestador
    # en la PC que tambien corre el orquestador: otro puerto y su IP de LAN
    python -m worker_node.run_peer --id BRYAN --master 192.168.1.50 --listen 8081 --advertise 192.168.1.50
    # con orquestador de respaldo (MASTER2 en la PC 192.168.1.51, puerto 8082)
    python -m worker_node.run_peer --id ERICK --master 192.168.1.50 --respaldo 192.168.1.51:8082

(desde phase2_hardware_semifl/). Necesita el CSV del dataset en data/, keys/<ID>.key y en authorized.txt
las publicas de TODOS (MASTER y los demas peers). Debe tener abierto en el firewall el puerto
--listen, porque los demas peers se conectan a el cuando le toca agregar.
"""
import argparse
import os
import sys

from common import config, data, datasets, reporting
from worker_node.peer import Peer, fallo_una_vez


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True, help="ID del peer (el de su clave en keys/)")
    ap.add_argument("--master", default=config.MASTER_HOST, help="IP del orquestador (o SFL_MASTER_HOST)")
    ap.add_argument("--port", type=int, default=config.PORT, help="puerto del orquestador")
    ap.add_argument("--respaldo", default=None, metavar="HOST[:PUERTO]",
                    help="orquestador de respaldo: se usa si el primario cae")
    ap.add_argument("--respaldo-id", default="MASTER2", help="ID del orquestador de respaldo")
    ap.add_argument("--listen", type=int, default=config.PORT, help="puerto en el que ESTE peer escucha")
    ap.add_argument("--advertise", default="", help="IP de LAN que se anuncia (vacio = la detectada)")
    ap.add_argument("--keydir", default=config.KEYDIR)
    ap.add_argument("--dataset", default="auto", choices=("auto", *datasets.NOMBRES),
                    help="auto (defecto): lo elige el orquestador y se lo envia al peer")
    ap.add_argument("--csv", default=None, help="ruta del CSV (por defecto data/<archivo del dataset>)")
    ap.add_argument("--hash-dim", type=int, default=datasets.HASH_DIM, help="AG News: igual que el orquestador")
    ap.add_argument("--max-rows", type=int, default=datasets.MAX_ROWS_AGNEWS, help="AG News: igual que el orquestador")
    ap.add_argument("--seed", type=int, default=42, help="debe coincidir con el del orquestador")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--max-idle", type=float, default=None)
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--log-dir", default="results/peer_logs")
    ap.add_argument("--estado-dir", default="results/peer_status",
                    help="donde se escribe <ID>.json con la config recibida y la calidad de los datos (dashboard)")
    ap.add_argument("--sim-bw", type=float, default=None, help="SOLO PRUEBAS: ancho de banda simulado (Mbps)")
    ap.add_argument("--sim-fallo-ronda", type=int, default=None,
                    help="SOLO PRUEBAS: si agrega en esta ronda (o despues), se cae una vez")
    args = ap.parse_args(argv)

    respaldo = None
    if args.respaldo:
        host, _, puerto = args.respaldo.partition(":")
        respaldo = (args.respaldo_id, host, int(puerto or config.PORT))
    reporting.configurar_logging(os.path.join(args.log_dir, f"{args.id}.log"), args.log_level, "peer")
    try:
        p = Peer(args.id, args.master, args.port, args.listen, args.advertise, args.keydir, csv=args.csv,
                 val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed, sim_bw_mbps=args.sim_bw,
                 sim_fallo_agregando=fallo_una_vez(args.sim_fallo_ronda) if args.sim_fallo_ronda else None,
                 dataset_name=args.dataset, hash_dim=args.hash_dim, max_rows=args.max_rows, respaldo=respaldo,
                 estado_dir=args.estado_dir)
    except (OSError, ValueError, data.DatasetError) as e:
        sys.exit(f"[CONFIG] {e}")
    try:
        p.start()
    except OSError as e:
        sys.exit(f"[X] no puedo escuchar en el puerto {args.listen}: {e} (¿otro proceso lo usa? usa --listen 8081)")
    try:
        ok = p.run(args.max_idle)
    except KeyboardInterrupt:
        ok = False
    finally:
        p.stop()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
