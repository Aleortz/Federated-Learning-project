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
                               hparams (incluye mu de FedProx), server (beta, eta_s, handoff),
                               state_holder, deadline_s, min_clients, [model: {W, b}] }
  agr  -> orq   round_report  {round, version, ok, W, b, responded, excluded, delivered,
                               clients, bytes, wait_s, agg_s, reason}

Plano de datos (directo entre peers, SIN pasar por el orquestador):
  peer -> agr   update        {round, version, n, W, b, metrics, train_time_s}
  agr  -> peer  global        {round, version+1, W, b}
  ant  -> agr   state_handoff {round, version, state: {vW, vb} | null}   (solo FedAvgM, al cambiar
                               de agregador con momentum_handoff = transfer)

Metodos: FedAvg y FedProx agregan igual (FedProx solo agrega el termino proximal mu al
entrenamiento local). FedAvgM guarda el momento v en el agregador; `state_holder` (lo indica
el orquestador) es el ultimo peer que agrego con exito y por lo tanto tiene v. Si el nuevo
agregador es otro, el holder le envia su v antes de entrenar; si no llega en handoff_timeout,
el nuevo agregador arranca con v = 0 ("lost"). Con momentum_handoff = reset siempre arranca en 0.

El modelo global lo tiene cada peer (el ultimo `global` recibido). El round_plan solo trae
`model` para el peer que se perdio el global anterior (caida, reingreso o ronda fallida).

Orquestador de respaldo: el peer conoce una lista de orquestadores [MASTER, MASTER2]. Si pierde
la sesion, prueba en ese orden; un respaldo inactivo contesta not_active y el peer lo deja y
vuelve a intentar con el primario. Cuando el respaldo toma el control, lo acepta y el peer se
registra ahi (con su particion: no hace falta repartir de nuevo).

Todo el estado lo toca UN hilo (run()); los hilos de red solo encolan mensajes.
"""
import json
import logging
import os
import queue
import threading
import time

import numpy as np

from common import config, data, datasets, transporte
from common.aggregation import UpdateInvalido, crear_agregador
from common.model import como_b
from common.malla import NodoMalla
from master_edge.aggregator import RondaAgregador
from worker_node.logistic_model import EntrenadorLocal
from worker_node.receptor import EnsambladorParticion

ORQ = config.MASTER_ID
TIPOS_DATOS = ("update", "global", "handshake", "ack", "state_handoff")


def calidad_local(X, y, n_classes, class_names=None, global_hist=None, n_total=None):
    """
    Proporcion y calidad de los datos LOCALES de un peer (lo muestra su dashboard):
    n y % del total, histograma y % por clase, clases presentes/ausentes, desbalance
    (clase mayor / clase menor presente), entropia normalizada de etiquetas, divergencia
    JS respecto de la distribucion global (0 = igual al total, 1 = disjunta) y filas duplicadas.
    """
    from common.metrics import jensen_shannon
    y = np.asarray(y).astype(int)
    hist = np.bincount(y, minlength=n_classes)[:n_classes].astype(int)
    n = int(hist.sum())
    pct = (hist / n).tolist() if n else [0.0] * n_classes
    nombres = list(class_names or [str(k) for k in range(n_classes)])
    presentes = [nombres[k] for k in range(n_classes) if hist[k] > 0]
    nz = hist[hist > 0]
    p = nz / nz.sum() if nz.size else nz
    entropia = max(0.0, float(-(p * np.log(p)).sum() / np.log(n_classes))) if nz.size and n_classes > 1 else 0.0
    out = {"n": n, "hist": hist.tolist(), "pct": [round(v, 4) for v in pct], "class_names": nombres,
           "classes_present": presentes, "classes_missing": [c for c in nombres if c not in presentes],
           # clase mayor / clase menor; None si falta alguna clase (desbalance infinito)
           "imbalance_ratio": round(float(nz.max() / nz.min()), 2) if nz.size == n_classes else None,
           "label_entropy": round(entropia, 4), "n_features": int(X.shape[1]) if X is not None else None}
    if global_hist is not None and sum(global_hist) > 0:
        g = np.asarray(global_hist, dtype=float)
        out["share"] = round(n / float(n_total or g.sum()), 4)
        out["global_pct"] = [round(v, 4) for v in (g / g.sum()).tolist()]
        out["js_vs_global"] = round(float(jensen_shannon(hist, g)), 4) if n else None
    if X is not None and n and X.shape[1] <= 500:           # duplicados: barato en los tabulares
        Xd = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
        unicas = np.unique(Xd.view(np.dtype((np.void, Xd.dtype.itemsize * Xd.shape[1]))).ravel()).size
        out["duplicates"] = int(n - unicas)
        out["duplicates_pct"] = round((n - unicas) / n, 4)
    return out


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
                 keydir=config.KEYDIR, dataset=None, csv=None, val_frac=0.10, test_frac=0.20,
                 seed=42, reconnect_s=config.RECONNECT_S, bind_host="0.0.0.0", sim_bw_mbps=None,
                 sim_fallo_agregando=None, dataset_name="adult", hash_dim=datasets.HASH_DIM, max_rows=None,
                 respaldo=None, estado_dir=None):
        """
        estado_dir:           carpeta donde se escribe <ID>.json con la configuracion recibida, la calidad
                              de los datos locales y las metricas por ronda (lo lee el dashboard del peer).
                              None = no se escribe.
        respaldo:             (id, host, port) del orquestador de respaldo, o None.
        sim_bw_mbps:          SOLO SIMULACION. Ancho de banda simulado (retardo bytes/bw antes de
                              transmitir datos); puede ser un callable ronda -> Mbps. None = red real.
        sim_fallo_agregando:  SOLO PRUEBAS. Funcion ronda -> bool: si devuelve True cuando este peer
                              es el agregador, se calla (no agrega ni reporta): simula su caida.
                              Ver fallo_una_vez().
        """
        self.id = peer_id
        self.log = logging.getLogger(f"peer.{peer_id}")
        self.orquestadores = [(ORQ, orq_host, orq_port)] + ([tuple(respaldo)] if respaldo else [])
        self.ids_orq = {o[0] for o in self.orquestadores}
        self.orq_id = None                                  # orquestador con el que hablo ahora
        # dataset_name None/"auto": el peer NO elige el dataset; lo carga cuando el orquestador le
        # manda experiment_config (dataset, semilla, splits). Asi no hay desajustes entre PCs.
        self._csv = csv
        self.ds, self.ds_nombre, self._ds_params = None, None, None
        self.n_classes, self.huella, self.ens_part = 2, None, None
        if dataset is not None:
            self._usar_dataset(dataset, dataset_name, None)
        elif dataset_name and dataset_name != "auto":
            self._usar_dataset(datasets.cargar(dataset_name, csv, val_frac, test_frac, seed, hash_dim, max_rows),
                               dataset_name, (dataset_name, seed, val_frac, test_frac, hash_dim, max_rows))
        self.reconnect_s = reconnect_s
        self.sim_bw, self.sim_fallo = sim_bw_mbps, sim_fallo_agregando
        self.q = queue.Queue()
        self.nodo = NodoMalla(peer_id, keydir=keydir, port=listen_port, advertise=advertise,
                              bind_host=bind_host, on_message=lambda p, m: self.q.put((p, m)),
                              on_disconnect=self._on_desc)
        self.entrenador = None
        self.W, self.b, self.version = None, None, -1       # ultimo modelo global conocido
        self.adelantados = {}                                # ronda -> [(origen, update)] llegados antes del plan
        self.handoffs = {}                                   # ronda -> state_handoff recibido (FedAvgM)
        self.servidor, self.estado_version = None, None      # agregador con estado (FedAvgM) y version que produjo
        self._handoff_rx_contado = 0                         # bytes de state_handoff ya atribuidos a una ronda
        self.ultimo_plan = 0
        self.estado_ruta = os.path.join(estado_dir, f"{peer_id}.json") if estado_dir else None
        self.info, self.particion, self.calidad, self.historial = None, None, None, []
        self.fase = "conectando"
        self._idx_local = None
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
        if peer_id == self.orq_id:
            self.log.warning("sesion con el orquestador %s perdida (%s)", peer_id, sentido)

    def _al_orq(self, msg):
        oid = self.orq_id
        if oid is None:
            raise ConnectionError("sin orquestador")
        self.nodo.send(oid, msg)

    def _mantener_control(self):
        """Mantiene la sesion con un orquestador (primario, si no el respaldo) y se registra tras
        cada (re)conexion."""
        avisado = False
        while not self._fin.is_set():
            if self.orq_id is None or self.orq_id not in self.nodo.conectados():
                errores = []
                for oid, host, port in self.orquestadores:
                    try:
                        self.nodo.conectar(oid, host, port)
                        self.orq_id = oid
                        self._registrar()
                        avisado = False
                        break
                    except (OSError, ConnectionError) as e:
                        errores.append(f"{oid} {host}:{port}: {e}")
                else:
                    self.orq_id = None
                    if not avisado:
                        self.log.warning("ningun orquestador disponible (%s); reintento cada %.1f s",
                                         "; ".join(errores), self.reconnect_s)
                        avisado = True
            self._fin.wait(self.reconnect_s)

    def _usar_dataset(self, ds, nombre, params):
        self.ds, self.ds_nombre, self._ds_params = ds, nombre, params
        self.n_classes = getattr(ds, "n_classes", 2)
        self.huella = ds.huella()
        self.ens_part = EnsambladorParticion(labels=ds.y)
        self.entrenador, self._idx_local, self.particion, self.calidad = None, None, None, None

    def _on_config(self, msg):
        """experiment_config del orquestador: cargar SU dataset y volver a registrarse."""
        params = (msg["dataset"], int(msg["seed"]), float(msg["val_frac"]), float(msg["test_frac"]),
                  int(msg["hash_dim"]), msg.get("max_rows"))
        if params == self._ds_params and msg.get("mismatch"):
            # mismo dataset y semilla que el orquestador pero otra huella: los DATOS o el CODIGO difieren
            self.log.error("mi copia de '%s' no coincide con la del orquestador (misma config). Haz 'git pull' y "
                           "revisa data/ (git checkout -- ../data/). Salgo.", params[0])
            self.fase = "error: dataset local distinto al del orquestador (git pull)"
            self._escribir_estado()
            self._fin.set()
            return "fin"
        self.fase = f"cargando {params[0]}"
        self._escribir_estado()
        self.log.info("el orquestador usa %s (seed %s): lo cargo", params[0], params[1])
        self._usar_dataset(datasets.cargar(params[0], self._csv if self.ds_nombre in (None, params[0]) else None,
                                           params[2], params[3], params[1], params[4], params[5]),
                           params[0], params)
        self._registrar()
        return None

    # ------------------------------------------------------------------ estado para el dashboard
    def _escribir_estado(self):
        if not self.estado_ruta:
            return
        est = {"id": self.id, "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": self.fase,
               "orchestrator": self.orq_id, "dataset": self.ds_nombre, "experiment": self.info,
               "partition": self.particion, "quality": self.calidad, "model_version": self.version,
               "rounds": self.historial[-200:]}
        try:
            os.makedirs(os.path.dirname(self.estado_ruta), exist_ok=True)
            tmp = self.estado_ruta + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(est, f, default=float)
            os.replace(tmp, self.estado_ruta)
        except OSError as e:
            self.log.warning("no pude escribir %s: %s", self.estado_ruta, e)

    def _recalcular_calidad(self):
        if self._idx_local is None:
            return
        X, y = self.ds.subset(self._idx_local)
        info = self.info or {}
        self.calidad = calidad_local(X, y, self.n_classes, info.get("class_names") or (self.particion or {}).get(
            "class_names"), info.get("global_hist"), info.get("n_total"))

    def _registrar(self):
        host, port = self.nodo.direccion()
        if self.ds is None:                                  # aun sin dataset: pedir la config
            self._al_orq({"type": "register", "needs_config": True, "listen_port": port, "host": host,
                          "version": self.version})
            self.log.info("conectado a %s: espero la configuracion del experimento", self.orq_id)
            self.fase = "esperando configuracion"
            self._escribir_estado()
            return
        self._al_orq({"type": "register", "data_fingerprint": self.huella,
                             "n_features": self.ds.n_features, "n_classes": self.n_classes,
                             "has_partition": self.entrenador is not None,
                             "listen_port": port, "host": host, "version": self.version})
        self.log.info("registrado ante el orquestador %s (escucho en %s:%s)", self.orq_id, host, port)
        self.fase = "registrado" if self.entrenador is None else "entrenando"
        self._escribir_estado()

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
        es_orq = origen == self.orq_id
        try:
            if tipo == "not_active" and origen in self.ids_orq:
                # respaldo en espera: el primario sigue vivo (o aun no se declaro caido)
                self.log.info("%s es respaldo inactivo; vuelvo a intentar con el primario", origen)
                self.nodo.desconectar(origen)
                if self.orq_id == origen:
                    self.orq_id = None
            elif es_orq and tipo == "experiment_config":
                return self._on_config(msg)
            elif es_orq and tipo == "experiment_info":
                self.info = {k: v for k, v in msg.items() if k != "type"}
                self._recalcular_calidad()
                self._escribir_estado()
            elif es_orq and tipo in ("partition", "partition_chunk"):
                self._on_particion(msg)
            elif es_orq and tipo == "probe":
                res = self.nodo.probe(msg["targets"], mantener=True)
                self._al_orq({"type": "probe_result", **res})
                self.log.info("probe: llego a %s, fallo %s", sorted(res["ok"]), res["fail"])
            elif es_orq and tipo == "round_plan":
                self._on_plan(msg)
            elif tipo == "global":
                self._on_global(origen, msg)
            elif tipo == "update":
                self.adelantados.setdefault(msg.get("round"), []).append((origen, msg))   # aun sin plan
            elif tipo == "state_handoff":
                self.handoffs[msg.get("round")] = msg
            elif es_orq and tipo == "sync":
                self.log.info("sync: ronda %s, version %s", msg.get("round"), msg.get("version"))
            elif es_orq and tipo == "fin":
                self.log.info("el orquestador finalizo el experimento (%s)", msg.get("reason"))
                self.fase = f"terminado ({msg.get('reason')})"
                self._escribir_estado()
                self._fin.set()
                return "fin"
        except (ValueError, KeyError, TypeError) as e:
            self.log.error("mensaje '%s' de %s invalido: %s", tipo, origen, e)
        except (OSError, ConnectionError) as e:
            self.log.warning("error de red atendiendo '%s': %s", tipo, e)
        return None

    # ------------------------------------------------------------------ particion y modelo
    def _on_particion(self, msg):
        if self.ens_part is None:                           # particion antes de tener dataset: ignorar
            return
        p = self.ens_part.agregar(msg)
        if p is None:
            return
        idx = np.asarray(p["indices"], dtype=np.int64)
        if not np.all(np.isin(idx, self.ds.train_idx)):
            raise ValueError("la particion incluye filas que no son de entrenamiento: rechazada")
        self.entrenador = EntrenadorLocal(*self.ds.subset(idx), n_classes=self.n_classes)
        self._idx_local = idx
        self.particion = {"scheme": p.get("scheme"), "alpha": p.get("alpha"), "position": p.get("client"),
                          "n": p["n"], "hist": p["hist"], "class_names": p.get("class_names")}
        self.fase = "particion recibida"
        self._recalcular_calidad()
        self._escribir_estado()
        self._al_orq({"type": "partition_ack", "n": p["n"], "hist": p["hist"]})
        self.log.info("particion %s recibida: %d muestras, hist %s", p["scheme"], p["n"], p["hist"])

    def _on_global(self, origen, msg):
        v = int(msg["version"])
        if v <= self.version:
            return
        self.W, self.b = transporte.desempaquetar(msg["W"]), como_b(transporte.desempaquetar(msg["b"]))
        self.version = v
        self.log.info("modelo global v%d recibido de %s", v, origen)

    def _modelo_para(self, plan):
        """(W, b) de la version del plan, o None si no lo tengo (espera un poco al global)."""
        if "model" in plan:
            m = plan["model"]
            self.W, self.b = transporte.desempaquetar(m["W"]), como_b(transporte.desempaquetar(m["b"]))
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
            elif msg.get("type") == "state_handoff":
                self.handoffs[msg.get("round")] = msg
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
                                    seed=hp["seed"] + plan["participants"].index(self.id),
                                    mu=float(hp.get("mu", 0.0)))         # mu > 0 solo con FedProx
        m = res["metrics"]
        self.fase = "entrenando"
        self.historial.append({"round": plan["round"], "version": plan["version"], "aggregator": plan["aggregator"],
                               "role": "agregador" if plan["aggregator"] == self.id else "participante",
                               "n": res["n"], "train_time_s": round(res["train_time_s"], 4),
                               **{k: (round(float(m[k]), 5) if m.get(k) is not None else None)
                                  for k in ("train_loss", "acc_before", "acc_after", "f1_after")}})
        self._escribir_estado()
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
        if not soy_agregador:
            self._enviar_handoff(plan)                           # FedAvgM: si tengo el momento, lo paso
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
        self.nodo.permitir(set(plan["participants"]) | self.ids_orq)     # el respaldo puede tomar el control
        agg = RondaAgregador(rid, plan["version"], plan["participants"], self.ds.n_features, self.n_classes)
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
                if msg.get("type") == "update" and msg.get("round") not in (None, rid):
                    self.adelantados.setdefault(msg.get("round"), []).append((origen, msg))   # de otra ronda
                elif msg.get("type") == "update":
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
                handoff = self._preparar_servidor(plan, fin)
                ta = time.perf_counter()
                W_avg, b_avg, pesos = agg.agregar()
                if self.servidor.con_estado and modelo is not None:
                    W, b = self.servidor.agregar(modelo[0], modelo[1], W_avg, b_avg)
                else:                                            # FedAvg/FedProx, o sin el global previo
                    W, b = W_avg, b_avg
                    if self.servidor.con_estado:
                        self.servidor.cargar(None)
                        handoff = "lost_no_model"
                self.estado_version = plan["version"] + 1
                agg_s = time.perf_counter() - ta
                rep["handoff"] = handoff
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
            # el state_handoff puede llegar ANTES de que empiece _agregar (el holder lo envia al recibir
            # el plan): se cuenta todo lo recibido de ese tipo que aun no se atribuyo a una ronda
            rx_handoff = self.nodo.contador.total(direccion="rx", tipo="state_handoff")
            rep["bytes"]["state_handoff"] = rx_handoff - self._handoff_rx_contado
            self._handoff_rx_contado = rx_handoff
            self._al_orq(rep)
            self.log.info("ronda %d AGREGADA por mi: %d/%d updates -> v%s", rid, len(responded),
                          len(plan["participants"]), rep["version"])
        finally:
            self.nodo.permitir(None)

    # ------------------------------------------------------------------ FedAvgM: estado del servidor
    def _enviar_handoff(self, plan):
        """Si soy el state_holder y agrega otro, le envio mi momento (o null si no lo tengo al dia)."""
        srv = plan.get("server", {})
        if (plan.get("method") != "fedavgm" or plan.get("state_holder") != self.id
                or srv.get("handoff", "transfer") != "transfer"):
            return
        estado = None
        if self.servidor is not None and self.servidor.con_estado and self.estado_version == plan["version"]:
            e = self.servidor.estado()
            if e is not None:
                estado = {"vW": transporte.empaquetar(e["vW"]), "vb": transporte.empaquetar(e["vb"])}
        msg = {"type": "state_handoff", "round": plan["round"], "version": plan["version"], "state": estado}
        try:
            self.nodo.conectar(plan["aggregator"], plan["host"], plan["port"])
            if estado is not None:
                self._retardo(len(str(estado["vW"])), plan["round"])
            self.nodo.send(plan["aggregator"], msg)
            self.log.info("ronda %d: state_handoff (%s) enviado a %s", plan["round"],
                          "momento" if estado else "sin estado", plan["aggregator"])
        except (OSError, ConnectionError, ValueError) as e:
            self.log.warning("ronda %d: no pude enviar el state_handoff a %s: %s", plan["round"], plan["aggregator"], e)

    def _preparar_servidor(self, plan, fin_ronda):
        """
        Deja listo self.servidor para agregar esta ronda. Devuelve el estado del handoff:
        not_needed (FedAvg/FedProx), first (no hay momento previo), local (yo tengo el momento),
        reset (variante reset), received, lost (no llego a tiempo o venia vacio).
        """
        srv = plan.get("server", {})
        metodo = plan.get("method", "fedavg")
        if metodo != "fedavgm":
            self.servidor = crear_agregador(metodo)
            return "not_needed"
        holder, rid = plan.get("state_holder"), plan["round"]
        local_ok = (holder == self.id and self.servidor is not None and self.servidor.con_estado
                    and self.estado_version == plan["version"])
        if local_ok:
            return "local"
        self.servidor = crear_agregador("fedavgm", srv.get("beta", 0.9), srv.get("lr", 1.0))
        if holder is None:
            return "first"
        if srv.get("handoff", "transfer") == "reset":
            return "reset"
        fin = min(time.time() + float(srv.get("timeout", 5.0)), max(fin_ronda, time.time() + 0.5))
        while rid not in self.handoffs and time.time() < fin:
            try:
                origen, msg = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            if msg.get("type") == "state_handoff":
                self.handoffs[msg.get("round")] = msg
            elif msg.get("type") == "fin":
                self.q.put((origen, msg))
                break
            else:
                self._atender(origen, msg)
        msg = self.handoffs.pop(rid, None)
        self.handoffs = {r: v for r, v in self.handoffs.items() if r is not None and r > rid}
        if not msg or not msg.get("state") or msg.get("version") != plan["version"]:
            self.log.warning("ronda %d: sin momento del agregador anterior (%s): v = 0", rid, holder)
            return "lost"
        try:
            st = msg["state"]
            self.servidor.cargar({"vW": transporte.desempaquetar(st["vW"]), "vb": transporte.desempaquetar(st["vb"])})
        except (KeyError, ValueError, UpdateInvalido) as e:
            self.log.warning("ronda %d: state_handoff invalido: %s", rid, e)
            self.servidor.cargar(None)
            return "lost"
        return "received"

    def _aceptar(self, agg, origen, msg, extra):
        try:
            m = {**msg, "W": transporte.desempaquetar(msg["W"]), "b": como_b(transporte.desempaquetar(msg["b"]))}
            agg.aceptar(origen, m)
            extra[origen] = {"n": msg["n"], "train_time_s": msg.get("train_time_s"),
                             **{k: msg.get("metrics", {}).get(k) for k in ("train_loss", "acc_before", "acc_after")}}
        except (UpdateInvalido, KeyError, ValueError) as e:
            self.log.warning("update de %s rechazado: %s", origen, e)
