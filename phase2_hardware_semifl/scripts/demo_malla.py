"""
DEMO de la comunicacion semidescentralizada + seleccion del agregador, en UNA maquina.

1 MASTER (orquestador ligero) + K peers como hilos, cada uno con su NodoMalla (servidor y
cliente a la vez) sobre sockets reales en 127.0.0.1, claves temporales en malla completa.
NO es el orquestador del proyecto (ese es master_edge/orquestador.py): no entrena, los
"modelos" son arrays aleatorios del tamano de AG News. Sirve para mostrar, con trafico
cifrado real:

  1. probe: el MASTER verifica a que peers llega y con que latencia;
  2. en cada ronda la politica (RR, Loteria o el agente D-UCB) elige el agregador;
  3. los peers abren sesion DIRECTA con el agregador de turno y le envian su update
     (empaquetado float32/base64; troceado si pasa de 60 KB);
  4. el agregador promedia, difunde el global y manda round_report al MASTER;
  5. el MASTER mide el tiempo de ronda, calcula la recompensa y actualiza la politica;
  6. bytes por tipo de mensaje contados en el canal.

Heterogeneidad: en 127.0.0.1 la red es ideal, asi que cada peer tiene un ancho de banda
simulado (retardo bytes/bw antes de transmitir). A mitad de la demo el peer mas rapido se
degrada (bw / 40).

    python -m scripts.demo_malla                         # agente D-UCB, 5 peers, 20 rondas
    python -m scripts.demo_malla --policy rr
    python -m scripts.demo_malla --grande                # modelos en float64: se trocean
"""
import argparse
import csv
import os
import tempfile
import threading
import time
import zlib

import numpy as np

from common import protocol as P
from common import transporte
from common.agente_ducb import recompensa
from common.malla import NodoMalla
from common.politicas import crear_politica
from common.simulacion import claves_temporales, puerto_libre

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class PeerDemo:
    """Peer: entrena (simulado), envia su update al agregador de turno y agrega cuando le toca."""

    def __init__(self, pid, keydir, bw_mbps, forma, enc, directorio):
        self.id, self.bw, self.forma, self.enc = pid, bw_mbps, forma, enc
        self.dir = directorio                               # id -> (host, port), lo publica el MASTER
        self.rng = np.random.default_rng(zlib.crc32(pid.encode()))
        self.lock = threading.Lock()
        self.ronda = None
        self.adelantados = {}                               # ronda -> {origen: W} llegados antes del plan
        self.nodo = NodoMalla(pid, keydir=keydir, port=puerto_libre(), bind_host="127.0.0.1",
                              on_message=self.mensaje).start()

    def retardo(self, nbytes):
        time.sleep(nbytes * 8 / (self.bw * 1e6))            # enlace simulado de este peer

    def mensaje(self, origen, msg):
        tipo = msg["type"]
        if tipo == "round_plan":
            threading.Thread(target=self.plan, args=(msg,), daemon=True).start()
        elif tipo == "update":
            self.recibir_update(origen, msg)

    def plan(self, p):
        W = self.rng.normal(size=self.forma)
        update = {"type": "update", "round": p["round"], "version": p["version"], "n": 1000,
                  "W": transporte.empaquetar(W, self.enc), "b": transporte.empaquetar(np.zeros(self.forma[1]), self.enc)}
        if p["aggregator"] == self.id:
            with self.lock:
                ups = {**self.adelantados.pop(p["round"], {}), self.id: W}
                self.adelantados = {k: v for k, v in self.adelantados.items() if k > p["round"]}
                self.ronda = {"plan": p, "updates": ups, "t0": time.perf_counter(), "nbytes": len(P.codificar(update))}
                r = self._completa()
            if r:
                self.cerrar(r)
            return
        host, port = self.dir[p["aggregator"]]
        try:
            self.nodo.conectar(p["aggregator"], host, port)
            self.retardo(len(P.codificar(update)))
            self.nodo.send(p["aggregator"], update)
        except (OSError, ConnectionError) as e:
            print(f"   [{self.id}] no pude enviar mi update a {p['aggregator']}: {e}")

    def _completa(self):
        """Con el lock tomado: si estan todos los updates, cierra la ronda y la devuelve."""
        r = self.ronda
        if r is None or len(r["updates"]) < len(r["plan"]["participants"]):
            return None
        self.ronda = None
        return r

    def recibir_update(self, origen, msg):
        W = transporte.desempaquetar(msg["W"])
        with self.lock:
            r = self.ronda
            if r is None or msg["round"] != r["plan"]["round"]:
                if r is None or msg["round"] > r["plan"]["round"]:   # llego antes que mi round_plan
                    self.adelantados.setdefault(msg["round"], {})[origen] = W
                return                                      # o es obsoleto
            if origen in r["updates"]:
                return                                      # duplicado
            r["updates"][origen] = W
            r = self._completa()
        if r:
            self.cerrar(r)

    def cerrar(self, r):
        p = r["plan"]
        nbytes = r["nbytes"]
        self.retardo(nbytes * (len(p["participants"]) - 1))   # el enlace del agregador recibe K-1 updates
        W = np.mean(list(r["updates"].values()), axis=0)
        glob = {"type": "global", "round": p["round"], "version": p["version"] + 1,
                "W": transporte.empaquetar(W, self.enc)}
        otros = [k for k in p["participants"] if k != self.id]
        self.retardo(nbytes * len(otros))                   # ... y difunde K-1 globales
        self.nodo.broadcast(glob, otros)
        host, port = self.dir["MASTER"]
        self.nodo.conectar("MASTER", host, port)
        self.nodo.send("MASTER", {"type": "round_report", "round": p["round"], "version": p["version"] + 1,
                                  "responded": sorted(r["updates"]), "agg_s": time.perf_counter() - r["t0"]})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="bandit", choices=("rr", "lottery", "bandit"))
    ap.add_argument("--peers", type=int, default=5)
    ap.add_argument("--rondas", type=int, default=20)
    ap.add_argument("--deadline", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grande", action="store_true", help="float64: el update pasa de 60 KB y se trocea")
    ap.add_argument("--out", default=os.path.join(_BASE, "results", "demo_malla"))
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    ids = [f"P{i + 1}" for i in range(args.peers)]
    bw = {k: float(np.exp(rng.uniform(np.log(3), np.log(100)))) for k in ids}
    rapido = max(bw, key=bw.get)
    forma, enc = (2048, 4), ("f64b64" if args.grande else "f32b64")
    pol = crear_politica(args.policy, args.seed)
    os.makedirs(args.out, exist_ok=True)

    with tempfile.TemporaryDirectory() as keydir:
        claves_temporales(keydir, ["MASTER"] + ids)          # malla: todos conocen a todos
        directorio = {}
        master = NodoMalla("MASTER", keydir=keydir, port=puerto_libre(), bind_host="127.0.0.1").start()
        directorio["MASTER"] = ("127.0.0.1", master.port)
        peers = {k: PeerDemo(k, keydir, bw[k], forma, enc, directorio) for k in ids}
        directorio.update({k: ("127.0.0.1", p.nodo.port) for k, p in peers.items()})
        try:
            print("\nAncho de banda simulado (Mbps): " + ", ".join(f"{k}={v:.0f}" for k, v in bw.items()))
            pr = master.probe([{"id": k, "host": h, "port": p} for k, (h, p) in directorio.items()], mantener=True)
            print(f"probe: alcanzables {sorted(pr['ok'])}, fallidos {pr['fail']}")
            candidatos = sorted(pr["ok"])
            filas, version = [], 0
            print(f"\n{'ronda':>5} {'agregador':>9} {'T (s)':>7} {'reward':>7}  nota")
            for t in range(1, args.rondas + 1):
                nota = ""
                if t == args.rondas // 2 + 1:
                    peers[rapido].bw /= 40
                    nota = f"<- {rapido} (el mas rapido) se degrada"
                a = pol.seleccionar(candidatos, {})
                plan = {"type": "round_plan", "round": t, "version": version, "aggregator": a,
                        "host": directorio[a][0], "port": directorio[a][1], "participants": candidatos,
                        "method": "fedavg", "deadline_s": args.deadline}
                t0 = time.perf_counter()
                master.broadcast(plan, candidatos)
                rep, fin = None, t0 + args.deadline
                while time.perf_counter() < fin:
                    r = master.recv(timeout=max(0.05, fin - time.perf_counter()))
                    if r and r[1].get("type") == "round_report" and r[1]["round"] == t:
                        rep = r[1]
                        break
                T = time.perf_counter() - t0
                fallo = rep is None
                cuota = pol.cuota(a) if hasattr(pol, "cuota") else 0.0
                rw = recompensa(T, args.deadline, fallo, cuota)
                pol.actualizar(a, rw)
                version += 0 if fallo else 1
                print(f"{t:>5} {a:>9} {T:>7.2f} {rw:>7.3f}  {'FALLO ' if fallo else ''}{nota}")
                filas.append({"ronda": t, "agregador": a, "t_ronda_s": round(T, 4), "fallo": fallo,
                              "reward": round(rw, 4), "bw_agregador_mbps": round(peers[a].bw, 2)})
            time.sleep(0.3)
            tot = {}
            for n in [master] + [p.nodo for p in peers.values()]:
                for tipo, v in n.contador.por_tipo("tx").items():
                    o = tot.setdefault(tipo, {"bytes": 0, "msgs": 0})
                    o["bytes"] += v["bytes"]
                    o["msgs"] += v["msgs"]
        finally:
            master.stop()
            for p in peers.values():
                p.nodo.stop()

    print("\nBytes transmitidos en la red (cifrados, todas las sesiones):")
    for tipo, v in sorted(tot.items(), key=lambda x: -x[1]["bytes"]):
        print(f"  {tipo:<14}{v['bytes']:>12,} B en {v['msgs']:>5} mensajes del canal")
    elegidos = [f["agregador"] for f in filas]
    print("\nVeces elegido como agregador: " + ", ".join(f"{k}={elegidos.count(k)}" for k in ids))
    print(f"Tiempo total: {sum(f['t_ronda_s'] for f in filas):.1f} s  | rondas fallidas: {sum(f['fallo'] for f in filas)}")
    nombre = f"{args.policy}{'_grande' if args.grande else ''}"
    with open(os.path.join(args.out, f"rondas_{nombre}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    with open(os.path.join(args.out, f"bytes_{nombre}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tipo", "bytes", "mensajes"])
        for tipo, v in sorted(tot.items()):
            w.writerow([tipo, v["bytes"], v["msgs"]])
    print(f"CSV en {args.out}")


if __name__ == "__main__":
    main()
