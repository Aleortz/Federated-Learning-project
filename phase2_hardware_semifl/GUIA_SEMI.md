# FL semidescentralizado: cómo funciona y cómo correrlo

> Todos los comandos se ejecutan **desde `phase2_hardware_semifl/`**.

## 1. Cómo funciona

```
                      ORQUESTADOR (PC de Bryan, ID MASTER, puerto 8080)
            registra · reparte índices · probe · POLÍTICA elige agregador · evalúa en test
                 │ round_plan ↓            ↑ round_report        (plano de CONTROL)
   ┌─────────────┼──────────────┬──────────────┬──────────────┐
 PEER A        PEER B         PEER C (agregador de la ronda t)    PEER D
   │  update ──────────────────►  │  ◄────────────── update  │     (plano de DATOS:
   │  ◄────────────── global ───  │  ─── global ────────────►│      directo entre peers)
```

- **Orquestador** (`master_edge/orquestador.py`): **no agrega**. Coordina, elige con la política (`--policy rr | lottery | bandit`) quién agrega en cada ronda, y evalúa el modelo global en el test independiente.
- **Peer** (`worker_node/peer.py`): entrena con sus datos. Cuando la política lo elige, **es el agregador**: recibe los updates de los demás por sesiones cifradas directas, valida, hace FedAvg, difunde el global y reporta al orquestador.
- **Comunicación**: el mismo canal seguro del CenFL (DH + ECDSA + AES-GCM) en **malla** (`common/malla.py`). Cada par de nodos que se comunica tiene su propia sesión.

### Una ronda, paso a paso

1. La política elige el agregador entre los peers listos y alcanzables por todos.
2. El orquestador envía `round_plan` a todos con la ronda, la versión del modelo, el agregador y su IP:puerto, los participantes y los hiperparámetros.
3. Cada peer entrena con **el global que le mandó el agregador anterior** y envía su `update` **directo** al agregador. El agregador también entrena y se incluye a sí mismo.
4. El agregador cierra la ronda cuando llegan todos o vence `round_timeout`. Si hay al menos `min_clients` updates válidos, hace FedAvg, envía el `global` a los peers y el `round_report` al orquestador.
5. El orquestador evalúa en el test, calcula la recompensa y actualiza la política.

El modelo **no pasa por el orquestador**. Solo lo reenvía en el `round_plan` a un peer que se perdió el global anterior: en la ronda 1, tras una caída, en un reingreso o después de una ronda fallida.

### Antes de la ronda 1

1. Cada peer se conecta al orquestador y envía `register`: huella del dataset, puerto donde escucha y su IP.
2. El orquestador reparte las particiones (solo índices) y cada peer las confirma.
3. **probe**: cada peer intenta abrir una sesión segura con todos los demás. Un peer al que alguien no puede llegar (firewall, IP) **no será agregador** (evento `peer_unreachable`), pero sigue entrenando.

### Fallos

| Qué pasa | Qué hace el sistema |
|---|---|
| Un peer no envía su update | El agregador agrega con los que llegaron si hay al menos `min_clients` |
| **El agregador se cae** | El orquestador no recibe `round_report` antes del deadline. La ronda falla, el modelo no cambia y la recompensa es −1. En el reintento la política elige a otro y el modelo se reenvía a todos. |
| Un peer se reconecta | Vuelve a registrarse, el orquestador lo sincroniza y le reenvía el modelo en el siguiente plan |
| Demasiadas rondas fallidas seguidas | El experimento aborta de forma controlada (`round_retries`) |

### Recompensa del agente

`r = −T / T_ref − β·f` (o −1 si el agregador no reportó). `T_ref` es **automático**: 4 veces la mediana de las rondas recientes, sin pasar de `round_timeout`. Si se normalizara directamente por el deadline (30 s), con rondas de 0.2 s todas las recompensas serían casi iguales y el agente no podría distinguir a nadie. Se puede fijar a mano con `--reward-tref`. Detalle de la política en `POLITICA_AGENTE.md`.

## 2. Probar en una sola PC (simulación)

```
python -m scripts.run_semi_local --policy bandit --n-clients 5 --rounds 30
python -m scripts.run_semi_local --policy rr --n-clients 5 --rounds 30 --heterogeneo --degradar 15
python -m scripts.run_semi_local --policy bandit --n-clients 5 --rounds 30 --heterogeneo --degradar 15
python -m scripts.run_semi_local --policy bandit --fallo-agregador 5          # caída del agregador
python -m scripts.run_semi_local --policy bandit --scheme noniid --alpha 0.3
```

- `--heterogeneo`: anchos de banda simulados de 0.1 a 10 Mbps. En 127.0.0.1 todos los peers son iguales y el modelo de Adult ocupa unos 0.6 KB, así que sin esto daría igual quién agregue.
- `--degradar R`: desde la ronda R el peer más rápido pasa a tener bw/40.

Una corrida (5 peers, 30 rondas, `--heterogeneo --degradar 15`):

| | Round-Robin | Agente D-UCB |
|---|---|---|
| Tiempo total | 9.3 s | **7.6 s (−18 %)** |
| Veces que eligió al peer más lento (0.2 Mbps) | 6 | **1** (exploración) |
| Veces que eligió al peer degradado después de la ronda 15 | 4 | **0** |
| Accuracy final (test) | 0.847 | 0.847 |

La accuracy es igual **a propósito**: con FedAvg el promedio no depende de quién lo calcula. Las políticas se diferencian en tiempo, bytes y robustez (ver sección 3.4 del PDF de diseño). Es una sola corrida y una sola semilla.

## 3. Correr en las 5 PCs

### Una sola vez: claves en malla

```
python -m common.keys --genkey <TU_ID>                 # cada uno, solo la suya (Bryan además: --genkey MASTER)
python -m common.keys --export <tu_id>.pub              # compartir este archivo en el grupo
# juntar los 6 archivos (MASTER + 5 peers) en claves_malla.txt
python -m common.keys --import claves_malla.txt         # en TODAS las PCs
python -m common.keys --list                            # comparar huellas entre todos
```

### Una sola vez: red

- **Todas** las PCs abren TCP 8080, porque cualquiera puede ser agregador. La de Bryan abre también el 8081. En PowerShell como administrador:
  `New-NetFirewallRule -DisplayName "SFL 8080" -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow`
- Todas en la misma red. Cada uno anota su IP con `ipconfig`.
- Prueba cruzada desde cada PC: `Test-NetConnection <IP_de_otro> -Port 8080`, con el otro ya corriendo.
- Todas con el mismo `data/adult.csv` y la misma `--seed`. Si no, la huella del dataset no coincide y el registro se rechaza.

### Arranque

```
# PC de Bryan: orquestador (puerto 8080)
python -m master_edge.run_orquestador --n-clients 5 --policy bandit --rounds 30 --round-timeout 30 --run-name semi_bandit

# PC de Bryan, otra terminal: su peer en el 8081, anunciando su IP de LAN (no 127.0.0.1)
python -m worker_node.run_peer --id BRYAN --master <IP_BRYAN> --listen 8081 --advertise <IP_BRYAN>

# Cada una de las otras 4 PCs
python -m worker_node.run_peer --id ERICK --master <IP_BRYAN>
```

El orden de arranque no importa: los peers reintentan la conexión. El orquestador espera hasta `--connect-timeout` (120 s) a que se registren los 5. Después reparte, hace el probe y arranca solo. Al terminar envía `fin` y los peers salen.

Para comparar políticas, se repite con `--policy rr` y `--policy lottery`, cambiando `--run-name`.

### Resultados (en la PC del orquestador, `results/<run-name>/`)

| Archivo | Contenido |
|---|---|
| `global_metrics.csv` | Por ronda: agregador, si cambió, accuracy/F1/pérdida en test, duración, recompensa, `t_ref_s`, bytes de update/global/handshake (los mide el agregador), bytes de control, modelos reenviados |
| `client_metrics.csv` | Por ronda y peer: estado (ok/timeout/aggregator_failed), n, peso FedAvg, métricas locales |
| `policy_trace.csv` | Por ronda: disponibles, elegido, motivo (exploración/explotación) y UCB, media y N de cada peer |
| `comm_bytes.csv` | Totales por plano (datos / control) y tipo de mensaje |
| `events.csv` | `registered`, `probe_done`, `peer_unreachable`, `aggregator_selected`, `aggregator_failed`, `round_aggregated`... |
| `summary.json`, `plots/`, `checkpoints/` | Resumen, gráficas y modelo + estado de la política por versión |

Los logs de cada peer quedan en `results/peer_logs/<ID>.log` de su PC.

### Problemas frecuentes

| Síntoma | Causa |
|---|---|
| `peer_unreachable` en events.csv | Ese peer tiene el 8080 cerrado o anunció una IP equivocada. Revisar firewall y `--advertise`. |
| `ningun peer es alcanzable por todos` | Firewall cerrado en todas las PCs, o red de la universidad que aísla clientes. Plan B: hotspot de un celular. |
| `register_rejected … NO coincide` | Otro `adult.csv` o otra `--seed` |
| `falta la clave publica` / `NO AUTORIZADO` | Falta alguna línea del `--import`. Comparar `--list`. |
| `no puedo escuchar en el puerto` | El puerto ya está en uso (en la PC de Bryan el peer va en `--listen 8081`) |
| `aggregator_failed` en todas las rondas | Los peers no llegan al agregador. Revisar el probe. |

## 4. Métodos de agregación y datasets

Ya están implementados FedProx y FedAvgM (con `state_handoff` al cambiar de agregador), los datasets Bank Marketing, Diabetes 012 y AG News, el modelo softmax, la métrica AUC, la línea base de aprendizaje tradicional y la grilla de experimentos. Cómo usarlos y cómo leer los resultados: **`METODOS_Y_DATASETS.md`**.

Ejemplo en las 5 PCs: todos con el mismo `--dataset`.

```
python -m master_edge.run_orquestador --n-clients 5 --dataset bank --method fedavgm --policy bandit --rounds 30
python -m worker_node.run_peer --id ERICK --master <IP_BRYAN> --dataset bank
```
