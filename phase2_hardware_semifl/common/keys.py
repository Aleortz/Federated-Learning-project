"""
Gestion de claves ECDSA P-256 (identidad de cada nodo). Desde phase2_hardware_semifl/:

    python -m common.keys --genkey MASTER            # en la PC del master
    python -m common.keys --genkey WORKER_1          # cada worker, en su PC

    python -m common.keys --addpub WORKER_2=04AB...  # agrega la PUBLICA de otro
    python -m common.keys --list                     # IDs y huellas

Malla (FL semidescentralizado: TODOS los nodos se conocen entre si):

    python -m common.keys --export mi_clave.txt      # escribe TUS lineas ID=PUBLICA
    python -m common.keys --import claves_malla.txt  # agrega todas las de un archivo de una vez

El archivo de --import acepta lineas ID=PUBLICA o lineas completas
"python -m common.keys --addpub ID=PUBLICA" (como las imprime --genkey); # = comentario.

Cada uno genera SOLO su propia clave; la privada nunca sale de su equipo.

Archivos (en keys/):
    <ID>.key         clave PRIVADA (64 hex). NUNCA se sube a GitHub (.gitignore).
    authorized.txt   ID=clave publica. No es secreta.

Quien necesita que:
    CenFL (estrella)   master: MASTER.key + publicas de TODOS los workers
                       worker: <su ID>.key + publica del MASTER (y la suya)
    Semi (malla)       cada nodo: <su ID>.key + publicas de TODOS los nodos (incluido MASTER)
"""
import argparse
import os
import sys

from cryptography.hazmat.primitives.asymmetric import ec

from common import protocol as P


def leer_pubs(keydir):
    ruta = os.path.join(keydir, "authorized.txt")
    out = {}
    if os.path.exists(ruta):
        with open(ruta) as f:
            for linea in f:
                linea = linea.strip()
                if linea and not linea.startswith("#") and "=" in linea:
                    pid, _, hexa = linea.partition("=")
                    out[pid.strip()] = hexa.strip().upper()
    return out


def escribir_pubs(keydir, pubs):
    os.makedirs(keydir, exist_ok=True)
    with open(os.path.join(keydir, "authorized.txt"), "w") as f:
        f.write("# ID=clave publica ECDSA P-256 (no es secreta)\n")
        for pid in sorted(pubs):
            f.write(f"{pid}={pubs[pid]}\n")


def leer_lineas_import(ruta):
    """Archivo -> lista de 'ID=PUBLICA' (acepta tambien '... --addpub ID=PUBLICA')."""
    out = []
    with open(ruta, encoding="utf-8-sig") as f:
        for n, linea in enumerate(f, 1):
            linea = linea.strip()
            if not linea or linea.startswith("#"):
                continue
            if "--addpub" in linea:
                linea = linea.split("--addpub", 1)[1].strip()
            if "=" not in linea:
                raise ValueError(f"{ruta}, linea {n}: se esperaba ID=PUBLICA")
            out.append(linea)
    return out


def agregar_pub(kd, pubs, item):
    """Valida y agrega 'ID=PUBLICA' a pubs. Lanza ValueError con un mensaje claro."""
    pid, _, hexa = item.partition("=")
    pid, hexa = pid.strip(), hexa.strip().upper()
    if not P.id_valido(pid) or not hexa:
        raise ValueError(f"Formato invalido '{item}'. Usa ID=CLAVE_PUBLICA_HEX.")
    try:
        pub = P.pub_desde_hex(hexa)
    except ValueError as e:
        raise ValueError(f"{pid}: {e} (¿se copio mal?).")
    propia = os.path.join(kd, pid + ".key")
    if os.path.exists(propia) and P.pub_bytes(P.cargar_priv(propia).public_key()) != P.pub_bytes(pub):
        raise ValueError(f"{pid}: esa publica no corresponde a tu {pid}.key.")
    if pubs.get(pid) == hexa:
        print(f"[=] {pid} ya estaba (huella {P.huella_pub(pub)}).")
        return
    if pid in pubs:
        print(f"[!] {pid} ya tenia otra clave publica: se reemplaza.")
    pubs[pid] = hexa
    print(f"[+] Agregada la publica de {pid} (huella {P.huella_pub(pub)}).")


def main():
    ap = argparse.ArgumentParser(description="Gestion de claves")
    ap.add_argument("--genkey", nargs="+", metavar="ID", help="genera TU par de claves")
    ap.add_argument("--addpub", action="append", metavar="ID=PUBLICA_HEX", help="agrega la publica de otro (repetible)")
    ap.add_argument("--list", action="store_true", help="lista IDs y huellas")
    ap.add_argument("--import", dest="importar", metavar="ARCHIVO",
                    help="agrega todas las publicas de un archivo (malla)")
    ap.add_argument("--export", metavar="ARCHIVO",
                    help="escribe las publicas de las que tienes la privada (ID=PUBLICA) para compartirlas")
    ap.add_argument("--force", action="store_true", help="con --genkey: sobrescribe una clave existente")
    ap.add_argument("--keydir", default=P.KEYDIR_DEFECTO)
    args = ap.parse_args()
    if not (args.genkey or args.addpub or args.list or args.importar or args.export):
        ap.print_help()
        return

    kd = args.keydir
    pubs = leer_pubs(kd)

    for pid in args.genkey or []:
        if not P.id_valido(pid):
            sys.exit(f"ID invalido '{pid}' (1 a 19 caracteres).")
        ruta = os.path.join(kd, pid + ".key")
        if os.path.exists(ruta) and not args.force:
            sys.exit(f"{ruta} ya existe. Para regenerarla usa --force (y avisa a los demas de tu nueva publica).")
        os.makedirs(kd, exist_ok=True)
        k = ec.generate_private_key(ec.SECP256R1())
        with open(ruta, "w") as f:
            f.write(k.private_numbers().private_value.to_bytes(32, "big").hex().upper() + "\n")
        pubs[pid] = P.pub_bytes(k.public_key()).hex().upper()
        print(f"[+] {pid}: privada en {ruta} (SECRETA).")
        print(f"    Comparte SOLO esta linea con los demas:\n    python -m common.keys --addpub {pid}={pubs[pid]}\n")

    items = list(args.addpub or [])
    if args.importar:
        try:
            items += leer_lineas_import(args.importar)
        except (OSError, ValueError) as e:
            sys.exit(str(e))
    nuevas = dict(pubs)
    for item in items:                      # todo o nada: si una linea falla no se escribe ninguna
        try:
            agregar_pub(kd, nuevas, item)
        except ValueError as e:
            sys.exit(f"{e}\nNo se modifico authorized.txt.")
    pubs = nuevas

    if args.genkey or items:
        escribir_pubs(kd, pubs)

    if args.export:
        propias = {pid: h for pid, h in pubs.items() if os.path.exists(os.path.join(kd, pid + ".key"))}
        if not propias:
            sys.exit("No tienes ninguna clave privada en keys/: genera la tuya con --genkey.")
        with open(args.export, "w", encoding="utf-8") as f:
            f.write("# Claves PUBLICAS (no son secretas). Importar con: python -m common.keys --import <archivo>\n")
            for pid in sorted(propias):
                f.write(f"{pid}={propias[pid]}\n")
        print(f"[+] {len(propias)} publica(s) escrita(s) en {args.export}: {', '.join(sorted(propias))}")

    if args.list:
        print(f"authorized.txt en {kd}:")
        for pid in sorted(pubs):
            priv = " (tengo su privada)" if os.path.exists(os.path.join(kd, pid + ".key")) else ""
            print(f"  {pid:19s} {P.huella_pub(P.pub_desde_hex(pubs[pid]))}{priv}")


if __name__ == "__main__":
    main()
