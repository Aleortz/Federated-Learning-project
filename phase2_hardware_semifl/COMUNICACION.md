# Capa de comunicación segura (master ↔ workers)

Autor: Bryan Amaya

Canal autenticado y cifrado por el que viajan los parámetros del modelo, la telemetría y el modelo global entre el master edge y los workers. La red Wi-Fi se trata como **no confiable**: toda la seguridad viene del protocolo.

Esta capa **no** implementa lógica de FL. `aggregator.py`, `scorer.py`, `cloud_sync.py`, `logistic_model.py` y `telemetry.py` la usan a través de dos clases: `MasterServer` y `WorkerClient`.

## Archivos

| Archivo | Contenido |
|---|---|
| `common/protocol.py` | Handshake, cifrado, key chain y codificación de mensajes JSON |
| `common/config.py` | ID e IP del master, puerto, carpeta de claves, tamaño máximo de mensaje |
| `common/keys.py` | Generación e intercambio de claves |
| `master_edge/server.py` | `MasterServer` y modo de prueba por consola |
| `worker_node/client.py` | `WorkerClient` y modo de prueba por consola |
| `scripts/atacante.py` | Pruebas de seguridad (ataques) |

Requiere `pip install cryptography` (ya está en `requirements.txt`). **Todos los comandos se ejecutan desde `phase2_hardware_semifl/`**, porque los módulos importan `common`.

## Uso desde el código de FL

### En el master

```python
from master_edge.server import MasterServer

srv = MasterServer()                    # usa keys/MASTER.key y keys/authorized.txt
srv.start()
srv.wait_workers(3, timeout=60)         # espera a 3 workers autenticados

srv.broadcast({"type": "global", "round": r, "W": W, "b": b})   # acepta arrays de numpy

worker_id, msg = srv.recv(timeout=30)   # (ID autenticado, dict) o None si vence el timeout
```

También está `srv.send(worker_id, msg)` para un worker concreto y `srv.workers()` para ver quién está conectado. Si se pasa `on_message=func` al constructor, `func(worker_id, msg)` se llama con cada mensaje en lugar de encolarlo.

### En el worker

```python
from worker_node.client import WorkerClient

cli = WorkerClient("WORKER_1", master_host="192.168.1.50")
cli.start()                             # se reconecta solo si se cae
cli.wait_connected(timeout=30)

msg = cli.recv(timeout=60)              # dict del master
cli.send({"type": "params", "round": msg["round"], "W": W_k, "b": b_k, "n": n_k})
```

### Mensajes

Cada mensaje es un `dict` con un campo `"type"`; el resto de los campos es libre. Los arrays de numpy se convierten solos a listas, y al recibirlos se reconstruyen con `np.array(msg["W"])`. Los floats viajan sin pérdida de precisión.

El grupo define los tipos de mensaje. Una propuesta:

| `type` | Dirección | Campos |
|---|---|---|
| `telemetry` | worker → master | cpu, ram, batería, etc. (para `scorer.py`) |
| `global` | master → worker | round, W, b |
| `params` | worker → master | round, W, b, n |
| `fin` | master → worker | — |

El ID que entregan `recv()` y `on_message` es el **autenticado en el handshake**: un worker no puede hacerse pasar por otro poniendo otro nombre dentro del mensaje.

Cada mensaje puede ocupar hasta 65535 bytes. Como referencia, el modelo de la phase 1 (103 coeficientes más el intercepto) ocupa unos 1.9 KB.

## Configuración de claves (una vez)

Cada nodo genera **solo su propia clave**. La privada (`keys/<ID>.key`) nunca sale de su PC y `keys/` está en el `.gitignore`.

```bash
python -m common.keys --genkey MASTER        # en la PC del master
python -m common.keys --genkey WORKER_1      # en cada PC worker, con su propio ID
```

Cada `--genkey` imprime una línea `python -m common.keys --addpub ID=04...` para compartir:

- **El master** ejecuta la línea de cada worker.
- **Cada worker** ejecuta la línea del master.

Para verificar, comparen las huellas de `python -m common.keys --list`: tienen que coincidir en todas las máquinas.

## Prueba manual

```bash
python -m master_edge.server                                  # PC master
python -m worker_node.client --id WORKER_1 --master <IP>      # cada worker
```

En el worker, cualquier texto o JSON que se escriba se envía al master. En el master, `@WORKER_1 texto` envía un mensaje a ese worker. `p` muestra el estado, `k` las cadenas de claves y `q` sale; `-v` activa los volcados hex.

En Windows hay que permitir el puerto TCP 8080 en el firewall de la PC del master. La IP del master se obtiene con `ipconfig`, y se puede fijar con `--master` o con la variable de entorno `SFL_MASTER_HOST`.

## Diseño criptográfico

| Función | Primitiva |
|---|---|
| Clave de sesión | Diffie-Hellman MODP 2048 (RFC 3526), efímero en cada sesión |
| Autenticación mutua | ECDSA P-256 sobre el transcript del handshake |
| Derivación | HKDF-SHA256 |
| Cifrado e integridad | AES-256-GCM, con la cabecera completa como AAD |
| Evolución de claves | Key chain: una clave nueva por mensaje |

```
Worker (initiator)                                   Master (responder)
  │── Hello: MAGIC, ID_W, N_W, Y_W ──────────────────────►│ ¿ID autorizado? si no → status 0
  │◄── status, ID_M, N_M, Y_M, SIG_M ─────────────────────│
  │  verifica SIG_M con la pública GRABADA del master      │
  │── SIG_W ──────────────────────────────────────────────►│ verifica con la pública de ID_W
  │◄── resultado ──────────────────────────────────────────│
     z = g^(x_W·x_M) mod p → HKDF → CK_W→M, CK_M→W, SID
```

`MK_n = HKDF(CK_n, "P1-MSG")` cifra el mensaje n y `CK_(n+1) = HKDF(CK_n, "P1-CHAIN")` avanza el estado. El receptor solo avanza su cadena después de autenticar el mensaje.

## Pruebas de seguridad

| Prueba | Cómo | Resultado esperado |
|---|---|---|
| Ciphertext alterado | `2` en la consola | RECHAZADO (GCM) |
| TAG alterado | `3` | RECHAZADO (GCM) |
| Replay | `4` | RECHAZADO (SEQ) |
| Remitente falsificado | `5` | RECHAZADO (ID_S) |
| Paquete forjado | `6` | RECHAZADO (GCM) |
| ID no autorizado | `python scripts/atacante.py <IP> no-autorizado` | status 0 |
| Suplantación sin clave | `python scripts/atacante.py <IP> suplantar WORKER_2` | firma inválida |
| Atacante interno | `python scripts/atacante.py <IP> miembro WORKER_2 WORKER_3` | firma inválida |
| Inyección sin handshake | `python scripts/atacante.py <IP> inyectar` | descartado |
| Master impostor (MITM) | `python scripts/atacante.py 0.0.0.0 servidor-falso` y apuntar un worker a esa IP | el worker corta |

Después de cada prueba, el siguiente mensaje normal tiene que ser aceptado: la sesión sigue sincronizada.

## Límites conocidos

- El canal protege los parámetros **en tránsito**. El master los ve en claro, porque los necesita para agregar. Esta capa no protege contra un master malicioso que intente inferir datos a partir de W_k; para eso está la perturbación de parámetros de la phase 1.
- No hay post-compromise security: quien obtenga `CK_n` puede derivar las claves siguientes hasta el próximo handshake.
- El master calcula DH y firma antes de comprobar que el worker tiene su clave privada (solo verifica que el ID esté autorizado). No hay rate limiting.

## Distribución de datos IID / non-IID

El master reparte a cada worker **solo los índices** de las filas que le tocan (los datos no viajan). La lógica viene de `CHANGE_REPO/fedlab-iid-noniid`: IID = permutación + `array_split`; non-IID = Dirichlet por clase (`alpha` bajo = más sesgo).

| Archivo | Contenido |
|---|---|
| `common/particion.py` | Algoritmos de partición, tabla de consola y gráfico |
| `master_edge/distribuidor.py` | `distribuir(srv, "iid"\|"noniid", labels)`: envía la partición en trozos por el canal seguro |
| `worker_node/receptor.py` | `recibir_particion(cli)`: reensambla, verifica el histograma y confirma con `partition_ack` |
| `scripts/demo_particiones.py` | Demo en un solo equipo con claves temporales |

Validación (tabla + `results/particiones_iid_vs_noniid.png`), desde `phase2_hardware_semifl/`:

    python -m scripts.demo_particiones --workers 4 --alpha 0.05

Con workers reales: `python -m master_edge.distribuidor --scheme noniid --workers N` en el master y `python -m worker_node.receptor --id WORKER_1 --master IP` en cada worker.

## Comunicación semidescentralizada (malla)

En el CenFL la topología era una **estrella**: solo el master escuchaba y solo él conocía la clave de todos. En el semidescentralizado el agregador rota entre los peers, así que **cada nodo es servidor y cliente a la vez** y cada par de nodos abre su propia sesión segura. El protocolo **no cambia** (mismo handshake, misma trama, mismas garantías): todo lo nuevo es aditivo.

| Archivo | Contenido |
|---|---|
| `common/malla.py` | `NodoMalla`: servidor + sesiones salientes, `send`/`recv`/`broadcast`, `probe`, `permitir`, contador de bytes del nodo |
| `common/transporte.py` | `empaquetar`/`desempaquetar` (float32 + base64) y troceado genérico (`trocear`, `enviar`, `Ensamblador`) para mensajes de más de 60 KB |
| `common/protocol.py` | (aditivo) `ContadorBytes`: bytes y mensajes por dirección, tipo y peer, contados en la red (trama completa, handshake y ACK) |
| `common/keys.py` | (aditivo) `--export` y `--import` para cargar todas las claves de la malla de una vez |
| `scripts/demo_malla.py` | Demo en un equipo: MASTER + 5 peers, agregador elegido por la política, tráfico cifrado real |

### Uso

```python
from common.malla import NodoMalla
from common import transporte

nodo = NodoMalla("ERICK", port=8080)              # en la PC del orquestador: port=8081
nodo.start()
nodo.conectar("DAVID", "192.168.1.23", 8080)      # sesión saliente (handshake con la pública GRABADA de DAVID)
nodo.send("DAVID", {"type": "update", "round": 7, "version": 6, "n": 4210,
                    "W": transporte.empaquetar(W), "b": transporte.empaquetar(b)})   # se trocea solo si hace falta
peer, msg = nodo.recv(timeout=30)                 # de cualquier sesión (entrante o saliente), ya reensamblado
W = transporte.desempaquetar(msg["W"])            # acepta también listas (formato del CenFL)

nodo.permitir(plan["participants"])               # el agregador solo acepta a los participantes de la ronda
nodo.probe([{"id": "ALEJO", "host": "192.168.1.20", "port": 8080}, ...])   # -> {"ok": {id: rtt_s}, "fail": [...]}
nodo.contador.por_tipo("tx")                      # {"update": {"bytes": ..., "msgs": ...}, "handshake": ..., ...}
nodo.direccion()                                  # (IP de LAN o --advertise, puerto) para anunciar en register
```

Si ya existe una sesión con un peer (por ejemplo, él se conectó a nosotros), `send` la reutiliza: el agregador responde a los peers por las sesiones que ellos abrieron.

### Claves en malla (una vez)

Cada nodo necesita la pública de **todos** los demás, incluido MASTER (6 identidades en las 5 PCs).

```
python -m common.keys --genkey ERICK                 # cada uno, solo la suya
python -m common.keys --export erick.pub             # escribe "ERICK=04..." para compartir
# se juntan los 6 archivos (7 con MASTER2) en claves_malla.txt (las públicas no son secretas)
python -m common.keys --import claves_malla.txt      # en cada nodo; todo o nada si una línea está mal
python -m common.keys --list                         # comparar huellas entre todos
```

Además, **todas** las PCs abren TCP 8080 en el firewall (antes solo el master), porque cualquiera puede ser agregador; la PC que corre el orquestador y un peer abre también el 8081.

### Medición de comunicación

`ContadorBytes` cuenta bytes **en la red**: cabecera + ciphertext + TAG de cada trama, más el handshake (`handshake`) y los ACK (`ack`). Los trozos de un mensaje grande se atribuyen al tipo original (campo `of` del `chunk`), así que `por_tipo()` da directamente bytes de `update`, `global`, `state_handoff`, etc. Un `MasterServer` o `WorkerClient` también aceptan `contador=` para compartir uno entre sesiones.

| Modelo | JSON de floats | float32 + base64 | ¿Cabe en un mensaje? |
|---|---:|---:|---|
| Adult, logística (93 parámetros) | ~1.9 KB | ~0.5 KB | Sí |
| AG News softmax-4 (8 196) | ~169 KB | ~44 KB | Solo en binario |
| AG News + momento (handoff FedAvgM) | ~338 KB | ~87 KB | No: 2 trozos |

### Orquestador de respaldo (MASTER2)

Mensajes nuevos del plano de control, todos por el mismo canal cifrado y autenticado:

| Mensaje | De → a | Contenido |
|---|---|---|
| `standby_hello` | MASTER2 → MASTER | "soy tu respaldo" |
| `orq_state` | MASTER → MASTER2 | Tras cada ronda: ronda, versión, pesos (float64, sin pérdida), peers (IP, puerto, partición), candidatos, estado de la política, tiempos para `T_ref`, rondas hechas, hash de la partición y huella del dataset |
| `not_active` | MASTER2 → peer | El respaldo aún no está activo: el peer se desconecta y vuelve a probar con MASTER |

Cada peer recibe la lista `[MASTER, MASTER2]` (`--respaldo IP:PUERTO`). Al perder la sesión de control, prueba en ese orden y acepta los mensajes de control solo del orquestador con el que tiene sesión en ese momento. Durante una agregación, `permitir()` admite a los dos orquestadores, para que el `round_plan` del respaldo no se descarte si toma el control a mitad de ronda. MASTER2 se autentica con su propia clave ECDSA, que todos deben tener en `authorized.txt`. Un peer no puede hacerse pasar por orquestador. Uso y límites en `GUIA_SEMI.md`.

### Cambios en el modelo de amenazas

- Ahora **cada peer que agrega ve en claro** los pesos de los demás durante su turno (antes solo el master). El canal sigue protegiendo el tránsito, pero la superficie de inferencia se reparte entre más nodos.
- Hay más sesiones, una por cada par que se comunica, y cada una tiene sus propias claves efímeras. Comprometer una sesión no expone las demás.
- `permitir()` es autorización **por rol** encima de la autenticación: un peer autenticado pero que no participa en la ronda no puede inyectar updates en el agregador (se descarta y queda en `rechazados`).

Demo (un equipo, sockets reales): `python -m scripts.demo_malla` (agente D-UCB), `--policy rr`, `--grande` (fuerza troceado).
