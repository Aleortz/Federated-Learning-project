"""
VERIFICACION PREVIA de un nodo antes de la prueba entre PCs (FL semidescentralizado).
Cada integrante lo corre en su PC (desde phase2_hardware_semifl/) y compara la salida con
los demas: version del codigo, huellas de claves y huella del dataset deben ser IGUALES.

    python -m scripts.verificar_nodo --id Erick
    python -m scripts.verificar_nodo --id Erick --escuchar 8080            # prueba de firewall (lado que recibe)
    python -m scripts.verificar_nodo --id BRYAN --conectar 172.23.1.5:8080 172.23.1.6:8080   # (lado que llama)

Prueba de firewall: uno deja corriendo --escuchar y los demas lo prueban con --conectar.
Es solo TCP (sin claves); la prueba completa con claves la hace el probe del orquestador.
"""
import argparse
import os
import socket
import subprocess
import sys
import time

from common import config, datasets, keys
from common import protocol as P
from common.malla import ip_lan

IDS_MALLA = ["MASTER", "MASTER2", "ALEJO", "BRYAN", "Cristian", "David", "Erick", "NODO6"]


def ok(msg):
    print(f"  [OK] {msg}")


def mal(msg):
    print(f"  [X]  {msg}")
    return 1


def version_codigo():
    try:
        r = subprocess.run(["git", "log", "-1", "--format=%h %s"], capture_output=True, text=True, timeout=5,
                           cwd=os.path.dirname(os.path.abspath(__file__)))
        return r.stdout.strip() or "?"
    except (OSError, subprocess.SubprocessError):
        return "? (sin git)"


def ips_locales():
    out = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            out.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in out if not ip.startswith(("127.", "169.254.")))


def revisar_claves(mi_id, keydir, esperados):
    fallos = 0
    pubs = keys.leer_pubs(keydir)
    if os.path.exists(os.path.join(keydir, mi_id + ".key")):
        ok(f"tengo mi clave privada keys/{mi_id}.key")
    else:
        fallos += mal(f"no existe keys/{mi_id}.key (python -m common.keys --genkey {mi_id})")
    for pid in esperados:
        if pid in pubs:
            print(f"       {pid:10s} {P.huella_pub(P.pub_desde_hex(pubs[pid]))}")
        else:
            fallos += mal(f"falta la publica de {pid} (python -m common.keys --import claves_malla.txt)")
    extra = sorted(set(pubs) - set(esperados))
    if extra:
        print(f"       (otras en authorized.txt: {', '.join(extra)})")
    return fallos


def puerto_libre(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("0.0.0.0", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def escuchar(port, segundos):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", port))
    s.listen(16)
    s.settimeout(1.0)
    print(f"\nEscuchando en TCP {port} durante {segundos:.0f} s (Ctrl+C para salir). IPs: {', '.join(ips_locales())}")
    fin = time.time() + segundos
    try:
        while time.time() < fin:
            try:
                c, addr = s.accept()
            except socket.timeout:
                continue
            print(f"  [OK] conexion desde {addr[0]}  -> el firewall de esta PC deja entrar el {port}")
            c.close()
    except KeyboardInterrupt:
        pass
    finally:
        s.close()


def conectar(destinos):
    fallos = 0
    print("\nPrueba TCP hacia otras PCs:")
    for d in destinos:
        host, _, p = d.partition(":")
        port = int(p or config.PORT)
        t0 = time.perf_counter()
        try:
            socket.create_connection((host, port), timeout=3).close()
            ok(f"{host}:{port} alcanzable ({(time.perf_counter() - t0) * 1000:.0f} ms)")
        except OSError as e:
            fallos += mal(f"{host}:{port} NO alcanzable: {e}  (esta corriendo --escuchar alli? firewall? misma red?)")
    return fallos


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True, help="tu ID (el de tu clave): ALEJO, BRYAN, Cristian, David, Erick")
    ap.add_argument("--dataset", default="adult", choices=datasets.NOMBRES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keydir", default=config.KEYDIR)
    ap.add_argument("--puertos", type=int, nargs="+", default=[8080],
                    help="puertos que esta PC usara (Bryan: 8080 8081; respaldo: 8080 8082)")
    ap.add_argument("--ids", nargs="+", default=IDS_MALLA, help="IDs cuyas publicas deben estar")
    ap.add_argument("--escuchar", type=int, default=None, metavar="PUERTO")
    ap.add_argument("--segundos", type=float, default=120)
    ap.add_argument("--conectar", nargs="+", default=None, metavar="IP[:PUERTO]")
    args = ap.parse_args(argv)

    fallos = 0
    print(f"Nodo {args.id}")
    print(f"\n1. Codigo: {version_codigo()}   (debe ser el MISMO commit en todas las PCs: git pull)")
    print(f"\n2. Python {sys.version.split()[0]}")

    print("\n3. Claves (las huellas deben coincidir en todas las PCs):")
    fallos += revisar_claves(args.id, args.keydir, args.ids)

    print(f"\n4. Dataset {args.dataset} (seed {args.seed}):")
    try:
        ds = datasets.cargar(args.dataset, None, 0.10, 0.20, args.seed, datasets.HASH_DIM, None)
        ok(f"huella {ds.huella()}  n_features={ds.n_features}  (debe ser IGUAL en todas las PCs)")
    except Exception as e:                      # noqa: BLE001 - se informa cualquier problema de datos
        fallos += mal(f"no se pudo cargar: {e}")

    print("\n5. Red:")
    print(f"       IP que se anunciaria: {ip_lan()}   todas: {', '.join(ips_locales()) or '-'}")
    print("       Si la anunciada NO es la del Wi-Fi comun, usar --advertise <IP_WIFI> en run_peer.")
    for port in args.puertos:
        if port == args.escuchar:
            continue
        if puerto_libre(port):
            ok(f"puerto {port} libre")
        else:
            fallos += mal(f"puerto {port} ocupado por otro proceso")

    if args.conectar:
        fallos += conectar(args.conectar)
    print(f"\n{'TODO OK' if not fallos else f'{fallos} problema(s)'}")
    if args.escuchar:
        escuchar(args.escuchar, args.segundos)
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
