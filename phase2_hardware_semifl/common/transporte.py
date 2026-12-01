"""
Transporte de modelos sobre el canal seguro (contrato: seccion 14.3 del diseno).

1. Serializacion compacta de arrays:
       empaquetar(W)  -> {"enc": "f32b64", "shape": [d, C], "data": "<base64>"}
       desempaquetar(obj) -> ndarray   (acepta tambien listas/escalares: formato del CenFL)
   float32 + base64 ocupa ~5.3 B por parametro frente a ~20 B en JSON.

2. Troceado generico: un mensaje cuyo JSON pasa de LIMITE_JSON (60 000 B) se parte en
       {"type": "chunk", "msg_id": "...", "i": 0, "n": 3, "of": "<type original>", "data": "<b64>"}
   y Ensamblador lo reconstruye. El campo "of" (aditivo) permite contar los bytes por tipo.

El canal (protocol.py) NO cambia: cada trozo es un mensaje normal, cifrado y autenticado
por separado, con su SEQ y su clave de la cadena.
"""
import base64
import json
import os
import time

import numpy as np

from common import protocol as P

LIMITE_JSON = 60_000                    # margen bajo el tope fisico de 65 535 B
ENCODINGS = {"f32b64": np.float32, "f64b64": np.float64}


# =====================================================================
#  Arrays
# =====================================================================
def empaquetar(arr, enc="f32b64"):
    """ndarray (o escalar) -> dict JSON-serializable."""
    if enc not in ENCODINGS:
        raise ValueError(f"encoding desconocido '{enc}' ({', '.join(ENCODINGS)})")
    a = np.asarray(arr, dtype=np.dtype(ENCODINGS[enc]).newbyteorder("<"))
    if not np.all(np.isfinite(a)):
        raise ValueError("no se empaquetan valores no finitos (NaN/Inf)")
    return {"enc": enc, "shape": list(a.shape), "data": base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()}


def desempaquetar(obj):
    """dict empaquetado, lista o escalar -> ndarray float64."""
    if isinstance(obj, dict):
        enc = obj.get("enc")
        if enc not in ENCODINGS:
            raise ValueError(f"encoding desconocido '{enc}'")
        dt = np.dtype(ENCODINGS[enc]).newbyteorder("<")
        crudo = base64.b64decode(obj["data"], validate=True)
        shape = tuple(int(x) for x in obj["shape"])
        if len(crudo) != dt.itemsize * int(np.prod(shape, dtype=np.int64)):
            raise ValueError(f"tamano incoherente: {len(crudo)} B para shape {shape}")
        return np.frombuffer(crudo, dtype=dt).reshape(shape).astype(np.float64)
    return np.asarray(obj, dtype=np.float64)


# =====================================================================
#  Troceado
# =====================================================================
def trocear(msg, limite=LIMITE_JSON):
    """dict -> lista de bytes JSON listos para Sesion.enviar (1 elemento si cabe)."""
    data = P.codificar(msg)
    if len(data) <= limite:
        return [data]
    paso = (limite - 200) * 3 // 4            # base64 crece 4/3; la envoltura del chunk < 200 B
    partes = [data[i:i + paso] for i in range(0, len(data), paso)]
    msg_id = os.urandom(8).hex()
    out = []
    for i, parte in enumerate(partes):
        c = P.codificar({"type": "chunk", "msg_id": msg_id, "i": i, "n": len(partes), "of": msg["type"],
                         "data": base64.b64encode(parte).decode()})
        assert len(c) <= limite, len(c)
        out.append(c)
    return out


def enviar(destino, msg, limite=LIMITE_JSON):
    """
    Envia `msg` troceandolo si hace falta. `destino` puede ser:
      - una Sesion de protocol.py (usa .enviar(bytes)),
      - un objeto con .send(dict) (WorkerClient, NodoMalla con peer fijado, ...),
      - una funcion f(bytes) o f(dict).
    Devuelve el numero de mensajes del canal usados.
    """
    piezas = trocear(msg, limite)
    for p in piezas:
        if isinstance(destino, P.Sesion):
            destino.enviar(p)
        elif hasattr(destino, "send"):
            destino.send(json.loads(p))
        else:
            destino(p)
    return len(piezas)


class Ensamblador:
    """
    Reconstruye mensajes troceados. agregar(msg):
      - un mensaje normal se devuelve tal cual;
      - un "chunk" devuelve None hasta que llega el ultimo trozo y entonces el dict original.
    Descarta mensajes incompletos tras `caducidad_s` y limita los pendientes (memoria acotada).
    """

    def __init__(self, caducidad_s=120.0, max_pendientes=32, max_trozos=4096):
        self.caducidad, self.max_pend, self.max_trozos = caducidad_s, max_pendientes, max_trozos
        self._pend = {}                        # msg_id -> (t0, n, {i: bytes})

    def agregar(self, msg):
        if msg.get("type") != "chunk":
            return msg
        self._purgar()
        try:
            mid, i, n = str(msg["msg_id"]), int(msg["i"]), int(msg["n"])
            parte = base64.b64decode(msg["data"], validate=True)
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"chunk malformado: {e}")
        if not (0 < n <= self.max_trozos and 0 <= i < n):
            raise ValueError(f"chunk fuera de rango (i={i}, n={n})")
        if mid not in self._pend:
            if len(self._pend) >= self.max_pend:
                raise ValueError("demasiados mensajes troceados pendientes")
            self._pend[mid] = (time.monotonic(), n, {})
        t0, n0, trozos = self._pend[mid]
        if n0 != n:
            raise ValueError(f"chunk {mid}: n inconsistente ({n} vs {n0})")
        trozos[i] = parte
        if len(trozos) < n:
            return None
        del self._pend[mid]
        out = P.decodificar(b"".join(trozos[k] for k in range(n)))
        if out.get("type") in ("text", "json"):
            raise ValueError(f"chunk {mid}: el mensaje reensamblado no es un JSON valido")
        return out

    @property
    def pendientes(self):
        return len(self._pend)

    def _purgar(self):
        ahora = time.monotonic()
        for mid in [m for m, (t0, _, _) in self._pend.items() if ahora - t0 > self.caducidad]:
            del self._pend[mid]
