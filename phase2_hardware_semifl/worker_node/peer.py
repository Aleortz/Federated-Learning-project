"""
Peer del FL SEMIDESCENTRALIZADO: participante que entrena y, cuando la politica lo elige,
AGREGADOR de la ronda.

Plano de control (con el orquestador, ID "MASTER"):
  peer -> orq   register      {data_fingerprint, n_features, has_partition, listen_port, host, version}
  orq  -> peer  partition(+chunk), sync, fin          (igual que el CenFL)
  peer -> orq   partition_ack {n, hist}
  orq  -> peer  probe         {targets: [{id, host, port}]}
  peer -> orq   probe_result  {ok: {id: rtt_s}, fail: [ids], handshake_s}
  orq  -> peer  round_plan    {round, version, aggregator, host, port, participants, method,
                               hparams, deadline_s, min_clients, [model: {W, b}] }
  agr  -> orq   round_report  {round, version, ok, W, b, responded, excluded, delivered,
                               clients, bytes, wait_s, agg_s, reason}

Plano de datos (directo entre peers, SIN pasar por el orquestador):
  peer -> agr   update        {round, version, n, W, b, metrics, train_time_s}
  agr  -> peer  global        {round, version+1, W, b}

El modelo global lo tiene cada peer (el ultimo `global` recibido). El round_plan solo trae
`model` para el peer que se perdio el global anterior (caida, reingreso o ronda fallida).

Todo el estado lo toca UN hilo (run()); los hilos de red solo encolan mensajes.
"""
import logging
import queue
import threading
import time

import numpy as np

from common import config, data, transporte
from common.aggregation import UpdateInvalido
from common.malla import NodoMalla
from master_edge.aggregator import RondaAgregador
from worker_node.logistic_model import EntrenadorLocal
from worker_node.receptor import EnsambladorParticion

ORQ = config.MASTER_ID
TIPOS_DATOS = ("update", "global", "handshake", "ack")


def fallo_una_vez(desde_ronda):
    """Para sim_fallo_agregando: el PRIMER agregador de una ronda >= desde_ronda se cae (una vez,
    aunque la funcion se comparta entre varios peers)."""
    estado = {"usado": False}
    lock = threading.Lock()

    def f(rid):
        with lock:
            if estado["usado"] or rid < desde_ronda:
                return False
            estado["usado"] = True
            return True
    return f


class Peer:
    def __init__(self, peer_id, orq_host, orq_port=config.PORT, listen_port=config.PORT, advertise="",
                 keydir=config.KEYDIR, dataset=None, csv=data.ADULT_CSV, val_frac=0.10, test_frac=0.20,
                 seed=42, reconnect_s=config.RECONNECT_S, bind_host="0.0.0.0", sim_bw_mbps=None,
                 sim_fallo_agregando=None):
        """
        sim_bw_mbps:          SOLO SIMULACION. Ancho de banda simulado (retardo bytes/bw antes de
                              transmitir datos); puede ser un callable ronda -> Mbps. None = red real.
        sim_fallo_agregando:  SOLO PRUEBAS. Funcion ronda -> bool: si devuelve True cuando este peer
                              es el agregador, se calla (no agrega ni reporta): simula su caida.
                              Ver fallo_una_vez().
        """
        self.id = peer_id
        self.log = logging.getLogger(f"peer.{peer_id}")
        self.orq = (orq_host, orq_port)
        self.ds = dataset or data.cargar(csv, val_frac, test_frac, seed)
        self.huella = self.ds.huella()
        self.reconnect_s = reconnect_s
        self.sim_bw, self.sim_fallo = sim_bw_mbps, sim_fallo_agregando
        self.q = queue.Queue()
        self.nodo = NodoMalla(peer_id, keydir=keydir, port=listen_port, advertise=advertise,
                              bind_host=bind_host, on_message=lambda p, m: self.q.put((p, m)),
                              on_disconnect=self._on_desc)
        self.ens_part = EnsambladorParticion(labels=self.ds.y)
        self.entrenador = None
        self.W, self.b, self.version = None, None, -1       # ultimo modelo global conocido
        self.adelantados = {}                                # ronda -> [(origen, update)] llegados antes del plan
        self.ultimo_plan = 0
        self._fin = threading.Event()
        self._registrar_ya = threading.Event()

    # ------------------------------------------------------------------ ciclo de vida
    def start(self):
        self.nodo.start()
        threading.Thread(target=self._mantener_control, daemon=True, name=f"{self.id}-ctrl").start()
        return self

    def stop(self):
        self._fin.set()
        self.nodo.stop()

    def _on_desc(self, peer_id, sentido):
        if peer_id == ORQ:
            self.log.warning("sesion con el orquestador perdida (%s)", sentido)

    def _mantener_control(self):
        """Mantiene la sesion con el orquestador y se registra tras cada (re)conexion."""
        avisado = False
        while not self._fin.is_set():
            if ORQ not in self.nodo.conectados():
                try:
                    self.nodo.conectar(ORQ, *self.orq)
                    self._registrar()
                    avisado = False
                except (OSError, ConnectionError) as e:
                    if not avisado:
                        self.log.warning("orquestador %s:%s no disponible (%s); reintento cada %.0f s",
                                         *self.orq, e, self.reconnect_s)
                        avisado = True
            self._fin.wait(self.reconnect_s)

    def _registrar(self):
        host, port = self.nodo.direccion()
        self.nodo.send(ORQ, {"type": "register", "data_fingerprint": self.huella,
                             "n_features": self.ds.n_features, "has_partition": self.entrenador is not None,
                             "listen_port": port, "host": host, "version": self.version})
        self.log.info("registrado ante el orquestador (escucho en %s:%s)", host, port)

    # ------------------------------------------------------------------ bucle principal
    def run(self, max_idle=None):
        """Atiende mensajes hasta 'fin' o stop(). Devuelve True si termino por 'fin'."""
        ultimo = time.time()
        while not self._fin.is_set():
            try:
                origen, msg = self.q.get(timeout=0.5)
            except queue.Empty:
                if max_idle and time.time() - ultimo > max_idle:
                    self.log.error("sin mensajes en %.0f s: abandono", max_idle)
                    return False
                continue
            ultimo = time.time()
            if self._atender(origen, msg) == "fin":
                return True
        return False

    def _atender(self, origen, msg):
        tipo = msg.get("type")
        try:
            if origen == ORQ and tipo in ("partition", "partition_chunk"):
                self._on_particion(msg)
            elif origen == ORQ and tipo == "probe":
                res = self.nodo.probe(msg["targets"], mantener=True)
                self.nodo.send(ORQ, {"type": "probe_result", **res})
                self.log.info("probe: llego a %s, fallo %s", sorted(res["ok"]), res["fail"])
            elif origen == ORQ and tipo == "round_plan":
                self._on_plan(msg)
            elif tipo == "global":
                self._on_global(origen, msg)
            elif tipo == "update":
                self.adelantados.setdefault(msg.get("round"), []).append((origen, msg))   # aun sin plan
            elif origen == ORQ and tipo == "sync":
                self.log.info("sync: ronda %s, version %s", msg.get("round"), msg.get("version"))
            elif origen == ORQ and tipo == "fin":
                self.log.info("el orquestador finalizo el experimento (%s)", msg.get("reason"))
                self._fin.set()
                return "fin"
        except (ValueError, KeyError, TypeError) as e:
            self.log.error("mensaje '%s' de %s invalido: %s", tipo, origen, e)
        except (OSError, ConnectionError) as e:
            self.log.warning("error de red atendiendo '%s': %s", tipo, e)
        return None

    # ------------------------------------------------------------------ particion y modelo
    def _on_particion(self, msg):
        p = self.ens_part.agregar(msg)
        if p is None:
            return
        idx = np.asarray(p["indices"], dtype=np.int64)
        if not np.all(np.isin(idx, self.ds.train_idx)):
            raise ValueError("la particion incluye filas que no son de entrenamiento: rechazada")
        self.entrenador = EntrenadorLocal(*self.ds.subset(idx))
        self.nodo.send(ORQ, {"type": "partition_ack", "n": p["n"], "hist": p["hist"]})
        self.log.info("particion %s recibida: %d muestras, hist %s", p["scheme"], p["n"], p["hist"])

    def _on_global(self, origen, msg):
        v = int(msg["version"])
        if v <= self.version:
            return
        self.W, self.b = transporte.desempaquetar(msg["W"]), float(transporte.desempaquetar(msg["b"]))
        self.version = v
        self.log.info("modelo global v%d recibido de %s", v, origen)

    def _modelo_para(self, plan):
        """(W, b) de la version del plan, o None si no lo tengo (espera un poco al global)."""
        if "model" in plan:
            m = plan["model"]
            self.W, self.b = transporte.desempaquetar(m["W"]), float(transporte.desempaquetar(m["b"]))
            self.version = plan["version"]
        fin = time.time() + 3.0
        while self.version < plan["version"] and time.time() < fin:   # el global puede venir en camino
            try:
                origen, msg = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            if msg.get("type") == "global":
                self._on_global(origen, msg)
            elif msg.get("type") == "update":
                self.adelantados.setdefault(msg.get("round"), []).append((origen, msg))
            else:
                self.q.put((origen, msg))                       # se atiende despues
                time.sleep(0.05)
        if self.version != plan["version"]:
            return None
        return self.W, self.b

    def _retardo(self, nbytes, ronda):
        if self.sim_bw:
            bw = self.sim_bw(ronda) if callable(self.sim_bw) else self.sim_bw
            time.sleep(nbytes * 8 / (bw * 1e6))

    def _entrenar(self, plan, W, b):
        hp = plan["hparams"]
        res = self.entrenador.ronda(W, b, hp["local_epochs"], hp["batch_size"], hp["lr"], hp["l2"],
                                    seed=hp["seed"] + plan["participants"].index(self.id))
        return {"type": "update", "round": plan["round"], "version": plan["version"], "n": res["n"],
                "W": transporte.empaquetar(res["W"]), "b": transporte.empaquetar(res["b"]),
                "metrics": res["metrics"], "train_time_s": res["train_time_s"]}

    # ------------------------------------------------------------------ ronda
    def _on_plan(self, plan):
        rid = plan["round"]
        if rid <= self.ultimo_plan:
            return
        self.ultimo_plan = rid
        self.adelantados = {r: v for r, v in self.adelantados.items() if r is not None and r >= rid}
        if self.id not in plan["participants"]:
            return
        if self.entrenador is None:
            self.log.warning("ronda %d sin particion local: no participo", rid)
            return
        modelo = self._modelo_para(plan)
        soy_agregador = plan["aggregator"] == self.id
        if soy_agregador:
            self._agregar(plan, modelo)
            return
        if modelo is None:
            self.log.warning("ronda %d: no tengo el modelo v%d; no participo", rid, plan["version"])
            return
        update = self._entrenar(plan, *modelo)
        try:
            self.nodo.conectar(plan["aggregator"], plan["host"], plan["port"])
            self._retardo(len(str(update["W"])), rid)
            self.nodo.send(plan["aggregator"], update)
            self.log.info("ronda %d: update enviado a %s", rid, plan["aggregator"])
        except (OSError, ConnectionError) as e:
            self.log.warning("ronda %d: no pude enviar mi update a %s: %s", rid, plan["aggregator"], e)

    def _agregar(self, plan, modelo):
        """Rol de agregador: recoge updates, FedAvg, difunde el global y reporta al orquestador."""
        rid, t0 = plan["round"], time.time()
        if self.sim_fallo and self.sim_fallo(rid):
            self.log.warning("SIMULACION: el agregador de la ronda %d se cae (no agrega ni reporta)", rid)
            return
        antes = {t: self.nodo.contador.total(tipo=t) for t in TIPOS_DATOS}
        self.nodo.permitir(set(plan["participants"]) | {ORQ})
        agg = RondaAgregador(rid, plan["version"], plan["participants"], self.ds.n_features)
        extra = {}
        try:
            if modelo is not None:                               # el agregador tambien entrena
                propio = self._entrenar(plan, *modelo)
                self._aceptar(agg, self.id, propio, extra)
            for origen, m in self.adelantados.pop(rid, []):
                self._aceptar(agg, origen, m, extra)
            fin = t0 + plan["deadline_s"]
            while agg.pendientes() and time.time() < fin:
                try:
                    origen, msg = self.q.get(timeout=min(0.2, max(0.01, fin - time.time())))
                except queue.Empty:
                    continue
                if msg.get("type") == "update":
                    self._aceptar(agg, origen, msg, extra)
                elif msg.get("type") == "fin":
                    self.q.put((origen, msg))
                    break
                else:
                    self._atender(origen, msg)
            agg.cerrar()
            otros_ok = len(agg.recibidos) - (self.id in agg.recibidos)
            self._retardo(otros_ok * (len(str(propio["W"])) if modelo is not None else 600), rid)   # enlace de entrada
            wait_s = time.time() - t0
            responded = sorted(agg.recibidos)
            rep = {"type": "round_report", "round": rid, "responded": responded,
                   "excluded": sorted(agg.pendientes()), "clients": extra, "wait_s": wait_s}
            if len(responded) < plan["min_clients"]:
                rep.update(ok=False, version=plan["version"], delivered=[],
                           reason=f"{len(responded)} updates validos (< min_clients={plan['min_clients']})")
            else:
                ta = time.perf_counter()
                W, b, pesos = agg.agregar()
                agg_s = time.perf_counter() - ta
                self.W, self.b, self.version = W, b, plan["version"] + 1
                glob = {"type": "global", "round": rid, "version": self.version,
                        "W": transporte.empaquetar(W), "b": transporte.empaquetar(b)}
                otros = [p for p in plan["participants"] if p != self.id]
                self._retardo(len(str(glob["W"])) * len(otros), rid)
                entregados = self.nodo.broadcast(glob, otros) + [self.id]
                rep.update(ok=True, version=self.version, W=glob["W"], b=glob["b"], delivered=sorted(entregados),
                           weights={k: round(v, 6) for k, v in pesos.items()}, agg_s=agg_s)
            time.sleep(0.05)                                     # que lleguen los ACK al contador
            rep["bytes"] = {t: self.nodo.contador.total(tipo=t) - antes[t] for t in TIPOS_DATOS}
            self.nodo.send(ORQ, rep)
            self.log.info("ronda %d AGREGADA por mi: %d/%d updates -> v%s", rid, len(responded),
                          len(plan["participants"]), rep["version"])
        finally:
            self.nodo.permitir(None)

    def _aceptar(self, agg, origen, msg, extra):
        try:
            m = {**msg, "W": transporte.desempaquetar(msg["W"]), "b": float(transporte.desempaquetar(msg["b"]))}
            agg.aceptar(origen, m)
            extra[origen] = {"n": msg["n"], "train_time_s": msg.get("train_time_s"),
                             **{k: msg.get("metrics", {}).get(k) for k in ("train_loss", "acc_before", "acc_after")}}
        except (UpdateInvalido, KeyError, ValueError) as e:
            self.log.warning("update de %s rechazado: %s", origen, e)
