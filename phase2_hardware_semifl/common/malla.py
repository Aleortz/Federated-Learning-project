"""
Comunicacion segura en MALLA para el FL semidescentralizado.

En el CenFL la topologia era una estrella: solo el MASTER escuchaba y solo el conocia la
clave de todos. Ahora cualquier peer puede ser agregador, asi que cada nodo es a la vez:
  - SERVIDOR: acepta sesiones de cualquier ID de su authorized.txt (MasterServer con su ID);
  - CLIENTE:  abre sesiones hacia otros nodos (handshake_iniciador con la clave GRABADA del otro).

El canal es el mismo (DH-2048 efimero + ECDSA P-256 mutuo + AES-256-GCM con cadena de claves
y anti-replay): cada par de nodos tiene su propia sesion con sus propias claves. Encima:
  - troceado automatico de mensajes > 60 KB (common/transporte.py);
  - contador de bytes del nodo por tipo de mensaje y por peer (protocol.ContadorBytes);
  - autorizacion por rol: permitir(ids) limita de quien se ACEPTAN mensajes (p. ej. solo los
    participantes del round_plan vigente); el resto se descarta y se registra;
  - probe(): comprueba a que nodos se llega y mide la latencia (verificacion previa a la ronda 1).

    from common.malla import NodoMalla
    nodo = NodoMalla("ERICK", port=8080)
    nodo.start()
    nodo.conectar("DAVID", "192.168.1.23", 8080)        # sesion saliente autenticada
    nodo.send("DAVID", {"type": "update", "W": transporte.empaquetar(W), ...})
    peer, msg = nodo.recv(timeout=30)                   # de cualquier sesion, ya reensamblado
    nodo.contador.por_tipo("tx")                        # {"update": {"bytes":..., "msgs":...}, ...}
    nodo.stop()

Requisito de claves: cada nodo tiene en authorized.txt la publica de TODOS los demas
(python -m common.keys --import claves_malla.txt).
"""
import logging
import queue
import socket
import threading
import time

from common import config, transporte
from common import protocol as P
from master_edge.server import MasterServer

log = logging.getLogger("malla")


def ip_lan():
    """IP de la interfaz que sale a la LAN (sin enviar paquetes). 127.0.0.1 si no hay red."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))          # UDP connect: solo elige interfaz, no envia nada
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class NodoMalla:
    def __init__(self, my_id, keydir=config.KEYDIR, port=config.PORT, advertise="", verbose=False,
                 bind_host="0.0.0.0", on_message=None, on_connect=None, on_disconnect=None):
        """
        port        puerto en el que ESTE nodo escucha (8081 en la PC que tambien corre el orquestador).
        advertise   IP que el nodo anuncia a los demas; vacio = IP de la LAN detectada.
        on_message(peer_id, msg)  si se da, recibe los mensajes (ya reensamblados) en vez de recv().
        on_connect(peer_id, sentido) / on_disconnect(peer_id, sentido): sentido "in" | "out".
        """
        self.id = my_id
        self.port = port
        self.advertise = advertise
        self.verbose = verbose
        self.on_message, self.on_connect, self.on_disconnect = on_message, on_connect, on_disconnect
        self.contador = P.ContadorBytes()
        self.inbox = queue.Queue()
        self.rechazados = []                       # (peer_id, tipo) descartados por permitir()
        self._permitidos = None
        self._ens = {}                             # peer_id -> transporte.Ensamblador
        self._salientes = {}                       # peer_id -> Sesion
        self._lock = threading.Lock()
        self.servidor = MasterServer(my_id, keydir, port, verbose, on_message=self._entrante,
                                     on_connect=lambda p: self._evento(self.on_connect, p, "in"),
                                     on_disconnect=lambda p: self._evento(self.on_disconnect, p, "in"),
                                     contador=self.contador, bind_host=bind_host)
        self.priv, self.autorizados = self.servidor.priv, self.servidor.autorizados

    # ------------------------------------------------------------------ ciclo de vida
    def start(self):
        self.servidor.start()
        return self

    def stop(self):
        with self._lock:
            salientes = list(self._salientes.values())
            self._salientes.clear()
        for s in salientes:
            s.cerrar()
        self.servidor.stop()

    def direccion(self):
        """(host, port) que este nodo anuncia en `register`."""
        return (self.advertise or ip_lan(), self.port)

    # ------------------------------------------------------------------ conexiones
    def conectar(self, peer_id, host, port, timeout=5.0):
        """Abre (o reutiliza) una sesion saliente autenticada con peer_id. Lanza ConnectionError."""
        with self._lock:
            s = self._salientes.get(peer_id)
            if s is not None and s.activa:
                return s
        if peer_id == self.id:
            raise ValueError("un nodo no se conecta consigo mismo")
        if peer_id not in self.autorizados:
            raise ConnectionError(f"no tengo la clave publica de '{peer_id}' (python -m common.keys --import ...)")
        t0 = time.perf_counter()
        try:
            c = socket.create_connection((host, port), timeout=timeout)
        except OSError as e:
            raise ConnectionError(f"{peer_id} ({host}:{port}) no alcanzable: {e}")
        t_tcp = time.perf_counter() - t0
        try:
            ses = P.handshake_iniciador(c, self.id, self.priv, peer_id, self.autorizados[peer_id],
                                        self.verbose, contador=self.contador)
        except (P.HandshakeError, OSError, ConnectionError, ValueError) as e:
            c.close()
            raise ConnectionError(f"handshake con {peer_id} fallido: {e}")
        ses.ip, ses.t_tcp = host, t_tcp
        with self._lock:
            vieja = self._salientes.get(peer_id)
            self._salientes[peer_id] = ses
        if vieja:
            vieja.cerrar()
        threading.Thread(target=self._rx_saliente, args=(ses,), daemon=True, name=f"{self.id}->{peer_id}").start()
        self._evento(self.on_connect, peer_id, "out")
        return ses

    def desconectar(self, peer_id):
        with self._lock:
            s = self._salientes.pop(peer_id, None)
        if s:
            s.cerrar()

    def conectados(self):
        """IDs con al menos una sesion activa (entrante o saliente)."""
        with self._lock:
            out = {p for p, s in self._salientes.items() if s.activa}
        return sorted(out | set(self.servidor.workers()))

    def ip_de(self, peer_id):
        """IP desde la que se conecto peer_id (sesion entrante o saliente), o None."""
        try:
            return getattr(self._sesion(peer_id), "ip", None)
        except ConnectionError:
            return None

    def _sesion(self, peer_id):
        with self._lock:
            s = self._salientes.get(peer_id)
        if s is not None and s.activa:
            return s
        with self.servidor._lock:
            s = self.servidor._sesiones.get(peer_id)
        if s is not None and s.activa:
            return s
        raise ConnectionError(f"no hay sesion con '{peer_id}'")

    # ------------------------------------------------------------------ mensajes
    def send(self, peer_id, msg):
        """Envia un dict a peer_id (por la sesion que exista), troceando si pasa de 60 KB.
        Devuelve el numero de mensajes del canal usados."""
        return transporte.enviar(self._sesion(peer_id), msg)

    def broadcast(self, msg, peer_ids):
        """Envia a varios; devuelve los IDs a los que llego."""
        ok = []
        for p in peer_ids:
            try:
                self.send(p, msg)
                ok.append(p)
            except (OSError, ConnectionError) as e:
                log.warning("%s: no se pudo enviar %s a %s: %s", self.id, msg.get("type"), p, e)
        return ok

    def recv(self, timeout=None):
        """(peer_id, msg) del siguiente mensaje completo, o None si vence el timeout."""
        try:
            return self.inbox.get(timeout=timeout)
        except queue.Empty:
            return None

    def permitir(self, peer_ids):
        """Solo se aceptan mensajes de estos IDs (None = de cualquier autorizado)."""
        with self._lock:
            self._permitidos = None if peer_ids is None else set(peer_ids)

    # ------------------------------------------------------------------ probe
    def probe(self, targets, timeout=5.0, mantener=False):
        """
        targets: [{"id", "host", "port"}]. Para cada uno abre una sesion autenticada (nueva, para
        medir) y mide el tiempo de conexion TCP (~1 RTT) y del handshake completo.
        Devuelve el cuerpo de un probe_result: {"ok": {id: rtt_s}, "fail": [ids], "handshake_s": {id: s}}.
        """
        ok, fail, hs = {}, [], {}
        for t in targets:
            pid = t["id"]
            if pid == self.id:
                continue
            try:
                self.desconectar(pid)
                ses = self.conectar(pid, t["host"], int(t["port"]), timeout)
                ok[pid], hs[pid] = round(ses.t_tcp, 6), round(ses.t_hs, 6)
                if not mantener:
                    self.desconectar(pid)
            except (OSError, ConnectionError, ValueError) as e:
                log.info("%s: probe a %s fallido: %s", self.id, pid, e)
                fail.append(pid)
        return {"ok": ok, "fail": sorted(fail), "handshake_s": hs}

    # ------------------------------------------------------------------ interno
    def _evento(self, cb, peer_id, sentido):
        if cb:
            try:
                cb(peer_id, sentido)
            except Exception as e:                      # un callback no debe tumbar la red
                log.error("callback de %s fallo: %s", self.id, e)

    def _entrante(self, peer_id, msg):
        with self._lock:
            permitidos = self._permitidos
            ens = self._ens.setdefault(peer_id, transporte.Ensamblador())
        if permitidos is not None and peer_id not in permitidos:
            tipo = msg.get("of", msg.get("type"))
            self.rechazados.append((peer_id, tipo))
            log.warning("%s: mensaje %s de %s descartado (no participa en la ronda)", self.id, tipo, peer_id)
            return
        try:
            completo = ens.agregar(msg)
        except ValueError as e:
            log.warning("%s: trozo invalido de %s: %s", self.id, peer_id, e)
            return
        if completo is None:
            return
        if self.on_message:
            self.on_message(peer_id, completo)
        else:
            self.inbox.put((peer_id, completo))

    def _rx_saliente(self, ses):
        try:
            while ses.activa:
                fr = ses.leer_frame()
                if fr[0] == "ack":
                    continue
                _, ok, seq, x = fr
                if not ok:
                    log.warning("%s: paquete de %s rechazado (SEQ %s): %s", self.id, ses.peer_id, seq, x)
                    continue
                self._entrante(ses.peer_id, P.decodificar(x))
        except (OSError, ConnectionError):
            pass
        finally:
            ses.cerrar()
            quitado = False
            with self._lock:
                if self._salientes.get(ses.peer_id) is ses:
                    del self._salientes[ses.peer_id]
                    quitado = True
            if quitado:
                self._evento(self.on_disconnect, ses.peer_id, "out")
