"""
Orquestador del FL SEMIDESCENTRALIZADO (plano de control). NO agrega.

Por experimento:
  1. espera a los peers (register: huella del dataset, puerto y host donde escuchan);
  2. reparte las particiones (indices) como en el CenFL;
  3. probe: cada peer prueba la conexion con los demas; un peer al que alguien no llega
     queda fuera de los candidatos a agregador (sigue entrenando);
  4. por ronda: la POLITICA elige el agregador entre los candidatos listos -> round_plan a
     todos -> los peers entrenan y envian su update DIRECTO al agregador -> el agregador
     hace FedAvg, difunde el global y manda round_report -> el orquestador evalua en test,
     calcula la recompensa y actualiza la politica;
  5. si no llega el round_report antes del deadline: ronda fallida (el modelo no cambia),
     recompensa minima, la politica elige a otro en el siguiente intento.

Salida en results/<run>/: global_metrics.csv (columnas del CenFL + aggregator, policy,
reward, bytes...), client_metrics.csv, events.csv, policy_trace.csv, comm_bytes.csv,
summary.json, config.json, checkpoints/ y plots/.

ORQUESTADOR DE RESPALDO (tolerancia a la caida del orquestador):
  - un segundo orquestador (ID "MASTER2", otra PC) arranca en modo espera con
    esperar_como_respaldo(): se conecta al primario y le manda standby_hello;
  - el primario le replica su estado tras cada ronda (orq_state: ronda, version, modelo,
    peers y particiones, candidatos, memoria de la politica, T_ref, rondas hechas...);
  - mientras espera, a un peer que se le conecte le responde not_active (no hay dos
    orquestadores activos a la vez si el primario vive);
  - si pierde al primario y no puede reconectarse en `failover_s`, toma el control:
    ejecutar(estado) sigue desde la ronda siguiente con el mismo modelo y el agente con su
    memoria. La ronda que estaba en curso se da por perdida (su numero se salta) y el plan
    reenvia el modelo a todos;
  - los peers tienen la lista [MASTER, MASTER2]: al perder la sesion prueban en ese orden.
  Si el primario termina normal, su `fin` tambien le llega al respaldo y este sale sin actuar.
"""
import hashlib
import csv
import json
import logging
import os
import queue
import time
from collections import deque

import numpy as np

from common import config, transporte
from common.agente_ducb import recompensa
from common.malla import NodoMalla
from common.model import como_b, crear_modelo
from common.politicas import desde_config
from master_edge.coordinador import CAMPOS_EVENTOS, _Csv
from master_edge.distribuidor import enviar_particion

log = logging.getLogger("master")

CAMPOS_GLOBALES = [
    "round", "version", "aggregator", "aggregator_changed", "policy", "method", "dataset", "expected", "responded",
    "excluded", "aggregated", "n_aggregated", "round_timeout_s", "duration_s", "wait_s", "agg_s", "eval_s",
    "val_loss", "val_accuracy", "test_loss", "test_accuracy", "test_precision_macro", "test_recall_macro",
    "test_f1_macro", "test_auc_macro", "reward", "t_ref_s", "bytes_update", "bytes_global", "bytes_handshake",
    "bytes_handoff", "bytes_data", "bytes_control", "models_resent", "state_holder", "handoff", "failed_reason",
    "elapsed_s",
]
CAMPOS_CLIENTES = ["round", "client", "status", "aggregator", "model_version", "n_samples", "fedavg_weight",
                   "local_train_loss", "local_acc_before", "local_acc_after", "train_time_s", "detail"]
CAMPOS_TRAZA = ["round", "disponibles", "elegido", "motivo", "ucb", "media", "N", "reward"]


class _CaidaSimulada(Exception):
    """SOLO PRUEBAS: el orquestador 'muere' sin avisar a nadie."""


def huella_manifiesto(manifiesto):
    """Hash de las particiones: el respaldo debe repartir exactamente lo mismo que el primario."""
    cl = manifiesto["clients"]
    claves = sorted(cl, key=lambda k: int(k)) if isinstance(cl, dict) else range(len(cl))
    partes = [list(map(int, cl[k]["indices"])) for k in claves]
    return hashlib.sha256(json.dumps(partes).encode()).hexdigest()[:16]


class Orquestador:
    def __init__(self, cfg, dataset_eval, manifiesto, out_dir, keydir=config.KEYDIR, port=config.PORT,
                 huella_datos=None, bind_host="0.0.0.0", n_classes=2, mi_id=config.MASTER_ID,
                 sim_caida_ronda=None):
        """
        mi_id:            ID con el que este orquestador se autentica (MASTER; el respaldo, MASTER2).
        sim_caida_ronda:  SOLO PRUEBAS. Tras enviar el round_plan de esa ronda el orquestador se
                          cae sin avisar (cierra sus sesiones), como si se apagara la PC.
        """
        self.cfg = cfg
        self.mi_id = mi_id
        self.sim_caida = sim_caida_ronda
        self.caido = False
        self.respaldos = set()        # orquestadores de respaldo conectados (reciben orq_state)
        self.en_espera = False        # True mientras ESTE orquestador es un respaldo inactivo
        self.tomo_control = None      # ronda desde la que este respaldo tomo el control
        self._hechas, self._seguidas = 0, 0
        self.n_classes = n_classes
        self.Xval, self.yval, self.Xte, self.yte = dataset_eval
        self.n_features = self.Xte.shape[1]
        self.manifiesto = manifiesto
        self.huella_part = huella_manifiesto(manifiesto)
        self.out, self.keydir, self.port, self.bind_host = out_dir, keydir, port, bind_host
        self.huella = huella_datos
        self.q = queue.Queue()
        self.nodo = None
        self.politica = desde_config(cfg)
        self.modelo = crear_modelo(self.n_features, n_classes)      # logistica (2 clases) o softmax
        self.holder = None            # FedAvgM: ultimo agregador con exito = quien tiene el momento v
        self.version, self.round_id = 0, 0
        self.peers = {}               # id -> {"host", "port", "pos", "listo"}
        self.candidatos = set()
        self.al_dia = set()           # peers que tienen el modelo de la version actual
        self.agregador_previo = None
        self.tiempos_ok = deque(maxlen=20)      # duracion de las rondas agregadas (para T_ref automatico)
        self.repartido = False
        self.abortado = None
        self.t0 = time.time()
        self.filas = []
        os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
        self.csv_glob = _Csv(os.path.join(out_dir, "global_metrics.csv"), CAMPOS_GLOBALES)
        self.csv_cli = _Csv(os.path.join(out_dir, "client_metrics.csv"), CAMPOS_CLIENTES)
        self.csv_ev = _Csv(os.path.join(out_dir, "events.csv"), CAMPOS_EVENTOS)
        self.csv_traza = _Csv(os.path.join(out_dir, "policy_trace.csv"), CAMPOS_TRAZA)

    # ------------------------------------------------------------------ utilidades
    def _t(self):
        return time.time() - self.t0

    def evento(self, event, client="", detail="", round_id=None):
        self.csv_ev.fila(ts=time.strftime("%Y-%m-%d %H:%M:%S"), elapsed_s=round(self._t(), 3),
                         round=self.round_id if round_id is None else round_id, version=self.version,
                         event=event, client=client, detail=detail)
        log.info("[evento] %-22s ronda=%s %s %s", event, self.round_id if round_id is None else round_id,
                 client, detail)

    def start(self):
        self.nodo = NodoMalla(self.mi_id, keydir=self.keydir, port=self.port, bind_host=self.bind_host,
                              on_message=lambda p, m: self.q.put(("msg", p, m)),
                              on_connect=lambda p, s: self.q.put(("connect", p, s)),
                              on_disconnect=lambda p, s: self.q.put(("disconnect", p, s))).start()

    def stop(self):
        if self.nodo and not self.caido:
            self.nodo.stop()
        for c in (self.csv_glob, self.csv_cli, self.csv_ev, self.csv_traza):
            c.cerrar()

    def _enviar(self, p, msg):
        try:
            self.nodo.send(p, msg)
            return True
        except (OSError, ConnectionError) as e:
            self.evento("send_failed", p, str(e))
            return False

    def _listos(self):
        conectados = set(self.nodo.conectados())
        return sorted(p for p, d in self.peers.items() if d["listo"] and p in conectados)

    # ------------------------------------------------------------------ eventos de red
    def _procesar(self, ev):
        """Atiende lo que puede llegar en cualquier fase. Devuelve (peer, msg) si es de la ronda."""
        kind, p, msg = ev
        if kind == "disconnect":
            if p in self.respaldos:
                self.respaldos.discard(p)
                self.evento("backup_disconnected", p)
            elif p in self.peers:
                self.peers[p]["listo"] = False
                self.al_dia.discard(p)
                self.evento("disconnected", p)
            return None
        if kind != "msg":
            return None
        tipo = msg.get("type")
        if tipo == "standby_hello":
            self.respaldos.add(p)
            self.evento("backup_registered", p, "recibira el estado tras cada ronda")
            if self.repartido:
                self._replicar_a(p)
        elif tipo == "register":
            self._on_register(p, msg)
        elif tipo == "partition_ack":
            self._on_ack(p, msg)
        elif tipo in ("round_report", "probe_result"):
            return p, msg
        else:
            self.evento("unexpected_message", p, f"tipo {tipo!r}")
        return None

    def _esperar(self, segundos, hasta=None):
        """Atiende eventos durante `segundos` o hasta que hasta() sea cierto."""
        fin = time.time() + segundos
        while time.time() < fin and not (hasta and hasta()):
            try:
                self._procesar(self.q.get(timeout=min(0.3, max(0.01, fin - time.time()))))
            except queue.Empty:
                pass

    def config_peer(self, mismatch=False):
        """Lo que el peer necesita para cargar EXACTAMENTE el mismo dataset (el peer no lo elige)."""
        c = self.cfg
        return {"type": "experiment_config", "dataset": c.dataset, "seed": c.seed, "val_frac": c.val_frac,
                "test_frac": c.test_frac, "hash_dim": c.hash_dim, "max_rows": c.max_rows, "mismatch": mismatch}

    def _on_register(self, p, msg):
        if msg.get("needs_config"):                   # peer sin dataset: se lo indicamos
            self.evento("config_sent", p, f"dataset {self.cfg.dataset}, seed {self.cfg.seed}")
            self._enviar(p, self.config_peer())
            return
        if (self.huella and msg.get("data_fingerprint") != self.huella) or                 msg.get("n_features") != self.n_features or msg.get("n_classes", 2) != self.n_classes:
            self.evento("register_rejected", p, "el dataset/preprocesamiento local NO coincide: le envio la config "
                        f"del orquestador ({self.cfg.dataset}, seed {self.cfg.seed})")
            self._enviar(p, self.config_peer(mismatch=True))
            return
        host = msg.get("host") or self.nodo.ip_de(p)
        if host in ("127.0.0.1", "localhost") and self.nodo.ip_de(p) not in ("127.0.0.1", None):
            host = self.nodo.ip_de(p)                 # anuncio local pero vino por la LAN: usar la IP real
        nuevo = p not in self.peers
        d = self.peers.setdefault(p, {"pos": None, "listo": False})
        d.update(host=host, port=int(msg["listen_port"]))
        self.evento("registered" if nuevo else "reconnected", p, f"escucha en {host}:{d['port']}")
        if self.repartido:
            if d["pos"] is None:
                libres = [i for i in range(self.cfg.n_clients) if i not in {x["pos"] for x in self.peers.values()}]
                if not libres:
                    self.evento("register_rejected", p, "no quedan particiones libres")
                    return
                d["pos"] = libres[0]
                self.evento("late_join", p, f"particion {libres[0]}")
            if msg.get("has_partition"):
                d["listo"] = True
                self._enviar_info(p)                   # reconexion o respaldo: que el peer sepa la config
            else:
                self._enviar_particion(p)
            if msg.get("version") != self.version:
                self.al_dia.discard(p)
            self._enviar(p, {"type": "sync", "round": self.round_id, "version": self.version})

    def _enviar_particion(self, p):
        pos = self.peers[p]["pos"]
        enviar_particion(self.nodo, p, self.manifiesto, self.manifiesto["clients"][pos], pos)
        self.evento("partition_sent", p, f"posicion {pos}, n={self.manifiesto['clients'][pos]['n']}")
        self._enviar_info(p)

    def info_experimento(self):
        """Lo que el peer necesita para mostrar la configuracion y la calidad de SUS datos."""
        cfg = self.cfg
        hists = [c["hist"] for c in self.manifiesto["clients"].values()]
        glob = [int(sum(h[k] for h in hists)) for k in range(len(hists[0]))] if hists else []
        return {"type": "experiment_info", "run": cfg.nombre, "orchestrator": self.mi_id, "dataset": cfg.dataset,
                "scheme": cfg.scheme, "alpha": cfg.alpha if cfg.scheme == "noniid" else None,
                "method": cfg.method, "mu": cfg.mu if cfg.method == "fedprox" else None,
                "server_momentum": cfg.server_momentum if cfg.method == "fedavgm" else None,
                "policy": cfg.policy, "fixed_aggregator": getattr(cfg, "fixed_aggregator", "") or None,
                "rounds": cfg.rounds, "n_clients": cfg.n_clients, "min_clients": cfg.min_clients,
                "local_epochs": cfg.local_epochs, "batch_size": cfg.batch_size, "lr": cfg.lr, "seed": cfg.seed,
                "class_names": list(self.manifiesto.get("class_names") or []), "global_hist": glob,
                "n_total": int(sum(glob))}

    def _enviar_info(self, p):
        try:
            self.nodo.send(p, self.info_experimento())
        except (OSError, ConnectionError, KeyError, IndexError) as e:
            self.evento("send_failed", p, f"experiment_info: {e}")

    def _on_ack(self, p, msg):
        d = self.peers.get(p)
        if not d or d["pos"] is None:
            return
        esperado = self.manifiesto["clients"][d["pos"]]
        if msg.get("n") == esperado["n"] and msg.get("hist") == esperado["hist"]:
            d["listo"] = True
            self.evento("partition_confirmed", p, f"posicion {d['pos']}, n={esperado['n']}")
        else:
            self.evento("partition_mismatch", p, "el histograma confirmado no coincide")

    # ------------------------------------------------------------------ fases previas
    def esperar_peers(self):
        cfg = self.cfg
        self._esperar(cfg.connect_timeout, hasta=lambda: len(self.peers) >= cfg.n_clients)
        if len(self.peers) < cfg.n_clients:
            if cfg.allow_partial_start and len(self.peers) >= cfg.min_clients:
                self.evento("partial_start", detail=f"{len(self.peers)} de {cfg.n_clients}: {sorted(self.peers)}")
            else:
                raise TimeoutError(f"solo {len(self.peers)} de {cfg.n_clients} peers se registraron en "
                                   f"{cfg.connect_timeout:.0f} s: {sorted(self.peers)}")

    def repartir(self):
        ids = sorted(self.peers)[:self.cfg.n_clients]
        for i, p in enumerate(ids):
            self.peers[p]["pos"] = i
            self._enviar_particion(p)
        self.repartido = True
        self._esperar(self.cfg.partition_timeout, hasta=lambda: all(self.peers[p]["listo"] for p in ids))
        faltan = [p for p in ids if not self.peers[p]["listo"]]
        if faltan:
            raise TimeoutError(f"particion sin confirmar por {faltan}")

    def verificar_conectividad(self):
        """probe: cada peer intenta abrir sesion con los demas. Candidato = alcanzable por todos."""
        listos = self._listos()
        targets = [{"id": p, "host": self.peers[p]["host"], "port": self.peers[p]["port"]} for p in listos]
        for p in listos:
            self._enviar(p, {"type": "probe", "targets": targets})
        resultados, fin = {}, time.time() + self.cfg.partition_timeout
        while len(resultados) < len(listos) and time.time() < fin:
            try:
                r = self._procesar(self.q.get(timeout=0.3))
            except queue.Empty:
                continue
            if r and r[1]["type"] == "probe_result":
                resultados[r[0]] = r[1]
        no_llegan = {p: [q for q, res in resultados.items() if p in res.get("fail", [])] for p in listos}
        self.candidatos = {p for p in listos if not no_llegan[p]}
        for p, quienes in no_llegan.items():
            if quienes:
                self.evento("peer_unreachable", p, f"no le llegan: {quienes}; no sera agregador")
        sin_resp = sorted(set(listos) - set(resultados))
        if sin_resp:
            self.evento("probe_timeout", detail=f"sin probe_result de {sin_resp}")
        rtts = {p: res.get("ok", {}) for p, res in resultados.items()}
        self.evento("probe_done", detail=f"candidatos={sorted(self.candidatos)} rtt_s={json.dumps(rtts)}")
        if not self.candidatos:
            raise RuntimeError("ningun peer es alcanzable por todos: revisar firewall (TCP) e IPs anunciadas")

    # ------------------------------------------------------------------ ronda
    def ejecutar_ronda(self):
        cfg = self.cfg
        self.round_id += 1
        rid, t0 = self.round_id, time.time()
        self._esperar(cfg.round_timeout, hasta=lambda: len(self._listos()) >= cfg.min_clients)
        participantes = self._listos()
        disponibles = sorted(set(participantes) & self.candidatos)
        fila = dict(round=rid, version=self.version, policy=cfg.policy, method=cfg.method, dataset=cfg.dataset,
                    state_holder=self.holder or "",
                    expected=len(participantes), round_timeout_s=cfg.round_timeout, responded=0,
                    excluded=0, aggregated=0, n_aggregated=0, failed_reason="", aggregator="")
        if len(participantes) < cfg.min_clients or not disponibles:
            fila["failed_reason"] = (f"solo {len(participantes)} peers listos" if len(participantes) < cfg.min_clients
                                     else "ningun candidato a agregador disponible")
            self.evento("round_failed", detail=fila["failed_reason"], round_id=rid)
            return self._cerrar(fila, t0)

        try:
            a = self.politica.seleccionar(disponibles, {})
        except ValueError as e:                     # p. ej. politica fija con su peer caido o mal escrito
            fila["failed_reason"] = f"la politica no pudo elegir: {e}"
            self.evento("round_failed", detail=fila["failed_reason"], round_id=rid)
            return self._cerrar(fila, t0)
        fila.update(aggregator=a, aggregator_changed=int(self.agregador_previo not in (None, a)))
        ctrl_antes = self.nodo.contador.total()
        plan = {"type": "round_plan", "round": rid, "version": self.version, "aggregator": a,
                "host": self.peers[a]["host"], "port": self.peers[a]["port"], "prev_aggregator": self.agregador_previo,
                "participants": participantes, "method": cfg.method, "min_clients": cfg.min_clients,
                "hparams": {"local_epochs": cfg.local_epochs, "batch_size": cfg.batch_size, "lr": cfg.lr,
                            "l2": cfg.l2, "seed": cfg.seed + 1000 * rid,
                            "mu": cfg.mu if cfg.method == "fedprox" else 0.0},
                "server": {"beta": cfg.server_momentum, "lr": cfg.server_lr, "handoff": cfg.momentum_handoff,
                           "timeout": cfg.handoff_timeout},
                "state_holder": self.holder,
                "deadline_s": cfg.round_timeout}
        modelo = {"W": transporte.empaquetar(self.modelo.W), "b": transporte.empaquetar(self.modelo.b)}
        reenvios = 0
        self.evento("aggregator_selected", a, f"politica={cfg.policy} disponibles={disponibles}", round_id=rid)
        for p in participantes:
            falta = p not in self.al_dia
            reenvios += falta
            self._enviar(p, {**plan, "model": modelo} if falta else plan)
        if self.sim_caida == rid:
            raise _CaidaSimulada()

        rep, fin = None, t0 + cfg.round_timeout + max(5.0, 0.25 * cfg.round_timeout)
        while time.time() < fin:
            try:
                r = self._procesar(self.q.get(timeout=0.3))
            except queue.Empty:
                continue
            if r and r[0] == a and r[1]["type"] == "round_report" and r[1].get("round") == rid:
                rep = r[1]
                break
        T = time.time() - t0
        # fallo del AGREGADOR = no reporto. Si reporto "sin quorum", la culpa no es suya: cuenta el tiempo.
        cuota = self.politica.cuota(a) if hasattr(self.politica, "cuota") else 0.0
        t_ref = self.t_ref()
        rw = recompensa(T, t_ref, fallo=rep is None, cuota=cuota, beta=cfg.reward_beta)
        if rep is not None and rep.get("ok"):
            self.tiempos_ok.append(T)
        self.politica.actualizar(a, rw)
        self.agregador_previo = a
        self._traza(rid, rw)
        b = (rep or {}).get("bytes", {})
        fila.update(reward=rw, t_ref_s=t_ref, models_resent=reenvios, bytes_update=b.get("update"), bytes_global=b.get("global"),
                    bytes_handshake=b.get("handshake"), bytes_handoff=b.get("state_handoff"),
                    handoff=(rep or {}).get("handoff", ""),
                    bytes_data=sum(b.get(k, 0) for k in ("update", "global", "handshake", "ack", "state_handoff"))
                    if b else None,
                    bytes_control=self.nodo.contador.total() - ctrl_antes)
        if rep is None:
            fila["failed_reason"] = f"el agregador {a} no envio round_report en {fin - t0:.0f} s"
            self.al_dia.clear()                       # nadie sabe si recibio un global: reenviar en el plan
            self.evento("aggregator_failed", a, fila["failed_reason"], round_id=rid)
            return self._cerrar(fila, t0, participantes)
        fila.update(responded=len(rep["responded"]), excluded=len(participantes) - len(rep["responded"]),
                    wait_s=rep.get("wait_s"), agg_s=rep.get("agg_s"))
        if not rep.get("ok"):
            fila["failed_reason"] = rep.get("reason", "el agregador no agrego")
            self.evento("round_failed", a, fila["failed_reason"], round_id=rid)
            return self._cerrar(fila, t0, participantes, rep)
        self.modelo.set_params(transporte.desempaquetar(rep["W"]), como_b(transporte.desempaquetar(rep["b"])))
        self.version = rep["version"]
        self.holder = a
        self.al_dia = set(rep.get("delivered", []))
        fila.update(version=self.version, aggregated=1, n_aggregated=len(rep["responded"]))
        self.checkpoint()
        self.evento("round_aggregated", a, f"clientes={rep['responded']} -> modelo v{self.version} "
                    f"T={T:.2f}s reward={rw:.3f}", round_id=rid)
        return self._cerrar(fila, t0, participantes, rep)

    def t_ref(self):
        """
        Normalizador de la recompensa. Con el deadline (30 s) y rondas de 0.2 s todas las
        recompensas quedarian en ~ -0.01 y el agente no distinguiria a nadie. Automatico:
        4 x mediana de las ultimas rondas agregadas (una ronda tipica ~ -0.25, una 4 veces mas
        lenta ~ -1), acotado por el deadline. Hasta tener 3 rondas, el deadline.
        """
        if self.cfg.reward_tref > 0:
            return self.cfg.reward_tref
        if len(self.tiempos_ok) < 3:
            return self.cfg.round_timeout
        return float(min(self.cfg.round_timeout, max(0.05, 4 * np.median(self.tiempos_ok))))

    def _traza(self, rid, rw):
        tr = getattr(self.politica, "traza", None)
        if tr:
            f = tr[-1]
            self.csv_traza.fila(round=rid, disponibles=" ".join(f["disponibles"]), elegido=f["elegido"],
                                motivo=f["motivo"], ucb=json.dumps(f["ucb"]), media=json.dumps(f["media"]),
                                N=json.dumps(f["N"]), reward=rw)

    def _cerrar(self, fila, t0, participantes=(), rep=None):
        rep = rep or {}
        clientes, pesos = rep.get("clients", {}), rep.get("weights", {})
        for p in participantes:
            c = clientes.get(p)
            self.csv_cli.fila(round=fila["round"], client=p, aggregator=fila.get("aggregator"),
                              status="ok" if c else ("aggregator_failed" if not rep else "timeout"),
                              model_version=fila["version"], n_samples=(c or {}).get("n"),
                              fedavg_weight=pesos.get(p), local_train_loss=(c or {}).get("train_loss"),
                              local_acc_before=(c or {}).get("acc_before"), local_acc_after=(c or {}).get("acc_after"),
                              train_time_s=(c or {}).get("train_time_s"))
        te = time.perf_counter()
        v = self.modelo.evaluar(self.Xval, self.yval, self.cfg.l2)
        t = self.modelo.evaluar(self.Xte, self.yte, self.cfg.l2)
        fila.update(eval_s=time.perf_counter() - te, duration_s=time.time() - t0, elapsed_s=self._t(),
                    val_loss=v["loss"], val_accuracy=v["accuracy"], test_loss=t["loss"],
                    test_accuracy=t["accuracy"], test_precision_macro=t["precision_macro"],
                    test_recall_macro=t["recall_macro"], test_f1_macro=t["f1_macro"], test_auc_macro=t["auc_macro"])
        fila["confusion"] = t["confusion"]
        self.csv_glob.fila(**fila)
        self.filas.append(fila)
        log.info("ronda %d: agregador %s | agregada=%d (%d/%d) | test acc %.4f | %.2f s | reward %s",
                 fila["round"], fila.get("aggregator") or "-", fila["aggregated"], fila["responded"],
                 fila["expected"], fila["test_accuracy"], fila["duration_s"], fila.get("reward"))
        return fila

    def checkpoint(self):
        for nombre in (f"global_v{self.version:03d}.npz", "latest.npz"):
            np.savez(os.path.join(self.out, "checkpoints", nombre), W=self.modelo.W, b=self.modelo.b,
                     version=self.version)
        est = self.politica.estado()
        if est is not None:
            with open(os.path.join(self.out, "checkpoints", "policy_state.json"), "w") as f:
                json.dump(est, f)

    # ------------------------------------------------------------------ respaldo
    def estado_replica(self):
        """Todo lo que un respaldo necesita para seguir el experimento desde aqui."""
        return {"type": "orq_state", "round": self.round_id, "version": self.version,
                "W": transporte.empaquetar(self.modelo.W, "f64b64"),
                "b": transporte.empaquetar(self.modelo.b, "f64b64"),
                "peers": {p: {"host": d.get("host"), "port": d.get("port"), "pos": d["pos"]}
                          for p, d in self.peers.items()},
                "candidatos": sorted(self.candidatos), "holder": self.holder,
                "agregador_previo": self.agregador_previo, "tiempos_ok": list(self.tiempos_ok),
                "politica": self.politica.estado(), "hechas": self._hechas, "seguidas": self._seguidas,
                "manifiesto": self.huella_part, "huella_datos": self.huella,
                "elapsed_s": round(self._t(), 3)}

    def _replicar_a(self, p):
        try:
            self.nodo.send(p, self.estado_replica())
        except (OSError, ConnectionError) as e:
            self.evento("backup_sync_failed", p, str(e))

    def _replicar(self):
        for p in sorted(self.respaldos):
            self._replicar_a(p)

    def esperar_como_respaldo(self, host, port, primario=config.MASTER_ID, failover_s=10.0):
        """
        Modo espera. Devuelve ("fin", None) si el primario termino normalmente, o
        ("takeover", estado) si se cayo (estado = ultimo orq_state, o None si cayo antes de repartir).
        Si nunca logra conectarse al primario sigue esperando (puede no haber arrancado aun).
        """
        self.en_espera = True
        estado, conectado_alguna_vez, perdido, ultimo_intento = None, False, None, 0.0
        self.evento("standby", detail=f"respaldo de {primario} en {host}:{port} (failover {failover_s:.0f} s)")
        try:
            while True:
                if primario not in self.nodo.conectados() and time.time() - ultimo_intento >= 1.0:
                    ultimo_intento = time.time()
                    try:
                        self.nodo.conectar(primario, host, port, timeout=2.0)
                        self.nodo.send(primario, {"type": "standby_hello"})
                        if perdido is not None or not conectado_alguna_vez:
                            self.evento("primary_connected", primario)
                        conectado_alguna_vez, perdido = True, None
                    except (OSError, ConnectionError) as e:
                        if conectado_alguna_vez and perdido is None:
                            perdido = time.time()
                            self.evento("primary_lost", primario, str(e))
                if perdido is not None and time.time() - perdido >= failover_s:
                    self.evento("takeover", primario,
                                f"sin {primario} por {time.time() - perdido:.1f} s; ultimo estado: ronda "
                                f"{estado['round'] if estado else '-'}")
                    return "takeover", estado
                try:
                    kind, p, msg = self.q.get(timeout=0.3)
                except queue.Empty:
                    continue
                if kind == "disconnect" and p == primario and conectado_alguna_vez and perdido is None:
                    perdido = time.time()
                    self.evento("primary_lost", primario, "sesion cerrada")
                elif kind == "msg" and p == primario and msg.get("type") == "orq_state":
                    estado = msg
                elif kind == "msg" and p == primario and msg.get("type") == "fin":
                    self.evento("primary_finished", primario, msg.get("reason", ""))
                    return "fin", None
                elif kind == "msg" and msg.get("type") == "register":
                    self._enviar(p, {"type": "not_active", "primary": primario})   # que vuelva al primario
        finally:
            self.en_espera = False

    def _reanudar(self, st):
        """Carga el estado replicado y espera a que los peers se vuelvan a registrar aqui."""
        if st.get("manifiesto") != self.huella_part:
            raise RuntimeError("la particion del respaldo no coincide con la del primario: usar los mismos "
                               "--dataset/--scheme/--alpha/--seed/--n-clients en ambos")
        if self.huella and st.get("huella_datos") not in (None, self.huella):
            raise RuntimeError("el dataset del respaldo no coincide con el del primario")
        self.round_id = int(st["round"]) + 1        # la ronda en curso al caer el primario se pierde
        self.version = int(st["version"])
        self.modelo.set_params(transporte.desempaquetar(st["W"]), como_b(transporte.desempaquetar(st["b"])))
        self.holder, self.agregador_previo = st.get("holder"), st.get("agregador_previo")
        self.tiempos_ok.extend(st.get("tiempos_ok", []))
        self.politica.cargar(st.get("politica"))
        self.candidatos = set(st.get("candidatos", []))
        self.peers = {p: {"host": d["host"], "port": d["port"], "pos": d["pos"], "listo": False}
                      for p, d in st["peers"].items()}
        self.repartido = True
        self.al_dia = set()                         # nadie sabe que version tiene: el plan reenvia el modelo
        self._hechas, self._seguidas = int(st.get("hechas", 0)), int(st.get("seguidas", 0))
        self.tomo_control = self.round_id + 1
        self.evento("resumed", detail=f"desde la ronda {self.round_id + 1}, modelo v{self.version}, "
                    f"{self._hechas} rondas ya agregadas, ronda {self.round_id} perdida")
        self._esperar(self.cfg.connect_timeout, hasta=lambda: all(d["listo"] for d in self.peers.values()))
        faltan = sorted(p for p, d in self.peers.items() if not d["listo"])
        if faltan:
            self.evento("resume_partial", detail=f"no volvieron: {faltan}")

    # ------------------------------------------------------------------ experimento
    def ejecutar(self, estado=None):
        """estado: orq_state replicado (respaldo que toma el control) o None (experimento nuevo)."""
        cfg = self.cfg
        self._hechas, self._seguidas = 0, 0
        try:
            if estado:
                self._reanudar(estado)
            else:
                self.esperar_peers()
                self.repartir()
                self.verificar_conectividad()
                self.evento("experiment_start", detail=f"{cfg.scheme}, {cfg.rounds} rondas, politica={cfg.policy}, "
                            f"min_clients={cfg.min_clients}")
                self._replicar()
            hechas, seguidas = self._hechas, self._seguidas
            while hechas < cfg.rounds:
                fila = self.ejecutar_ronda()
                if fila["aggregated"]:
                    hechas, seguidas = hechas + 1, 0
                    self._hechas, self._seguidas = hechas, seguidas
                    self._replicar()
                    self._esperar(cfg.round_delay)
                    continue
                seguidas += 1
                self._hechas, self._seguidas = hechas, seguidas
                self._replicar()
                if seguidas > cfg.round_retries:
                    self.abortado = f"{seguidas} rondas fallidas seguidas: {fila['failed_reason']}"
                    self.evento("experiment_aborted", detail=self.abortado)
                    break
                self.evento("round_retry", detail=f"reintento {seguidas}/{cfg.round_retries}")
                self._esperar(cfg.retry_interval)
        except _CaidaSimulada:
            self.caido = True
            self.abortado = f"caida simulada del orquestador en la ronda {self.round_id}"
            self.evento("simulated_crash", detail="se cierran todas las sesiones sin avisar")
            self.nodo.stop()
        except KeyboardInterrupt:
            # Ctrl+C. Con un respaldo conectado se comporta como una caida (sin 'fin') para que este
            # tome el control; sin respaldo, se avisa a los peers como siempre.
            self.abortado = f"interrumpido (Ctrl+C) en la ronda {self.round_id}"
            if self.respaldos:
                self.caido = True
                self.evento("interrupted", detail=f"sin avisar: el respaldo {sorted(self.respaldos)} toma el control")
                self.nodo.stop()
            raise
        finally:
            self.evento("experiment_end", detail=self.abortado or "completado")
            if self.nodo and not self.caido:
                for p in self.nodo.conectados():
                    self._enviar(p, {"type": "fin", "reason": self.abortado or "completed"})
                time.sleep(0.3)
                self._guardar_bytes()
        return self.resumen()

    def _guardar_bytes(self):
        """Bytes del plano de datos (reportados por cada agregador) y de control (orquestador)."""
        with open(os.path.join(self.out, "comm_bytes.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["plano", "tipo", "bytes"])
            for k in ("update", "global", "handshake", "state_handoff"):
                col = "bytes_handoff" if k == "state_handoff" else f"bytes_{k}"
                w.writerow(["datos", k, sum(fi.get(col) or 0 for fi in self.filas)])
            for tipo, v in sorted(self.nodo.contador.por_tipo().items()):
                w.writerow(["control", tipo, v["bytes"]])

    def resumen(self):
        fil = self.filas
        ag = [f for f in fil if f["aggregated"]]
        ult = fil[-1] if fil else {}
        elegidos = [f["aggregator"] for f in fil if f.get("aggregator")]
        return {
            "architecture": "semidecentralized", "policy": self.cfg.policy, "scheme": self.cfg.scheme,
            "dataset": self.cfg.dataset, "method": self.cfg.method,
            "alpha": self.cfg.alpha if self.cfg.scheme == "noniid" else None,
            "run": self.cfg.nombre, "rounds_requested": self.cfg.rounds, "rounds_completed": len(ag),
            "rounds_failed": len(fil) - len(ag), "attempts": len(fil), "aborted": self.abortado,
            "final_model_version": self.version, "final_test_accuracy": ult.get("test_accuracy"),
            "final_test_loss": ult.get("test_loss"), "final_test_f1_macro": ult.get("test_f1_macro"),
            "final_test_auc_macro": ult.get("test_auc_macro"),
            "handoffs": {k: sum(1 for f in fil if f.get("handoff") == k)
                         for k in ("received", "lost", "reset", "local", "first", "lost_no_model")
                         if any(f.get("handoff") == k for f in fil)},
            "bytes_handoff_total": int(sum(f.get("bytes_handoff") or 0 for f in fil)),
            "final_confusion_matrix": ult.get("confusion"),
            "aggregator_counts": {p: elegidos.count(p) for p in sorted(set(elegidos))},
            "aggregator_changes": sum(f.get("aggregator_changed") or 0 for f in fil),
            "total_reward": float(sum(f.get("reward") or 0 for f in fil)),
            "bytes_data_total": int(sum(f.get("bytes_data") or 0 for f in fil)),
            "bytes_control_total": int(self.nodo.contador.total()) if self.nodo else None,
            "total_time_s": round(self._t(), 3),
            "mean_round_time_s": float(np.mean([f["duration_s"] for f in fil])) if fil else None,
            "candidates": sorted(self.candidatos),
            "orchestrator_id": self.mi_id,
            "took_over_at_round": self.tomo_control,
        }
