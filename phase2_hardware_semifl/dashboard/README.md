# Panel del FL semidescentralizado

Panel local para configurar, ejecutar y observar todo el proyecto desde el navegador. Lo inició Alejo como panel de diseño y monitor del CenFL; las versiones 2 y 3 lo conectan con todo el sistema:

| Parte del proyecto | Cómo se usa desde el panel |
|---|---|
| FL semidescentralizado (simulación) | Pestaña «Semidescentralizado» |
| Orquestador y peers **reales** (demo en las 5 PCs) | Pestaña «Demo física»: rol Orquestador o Peer → lanza `run_orquestador` / `run_peer` y muestra su log |
| CenFL original | Pestaña «CenFL» (o política «Fija» con los datasets nuevos) |
| 4 datasets, 3 métodos, 4 políticas, Dirichlet | Formulario (secciones 01 a 06) |
| Partición por peer y modelo global final | Paneles «Partición de datos por peer» y «Modelo global final» (matriz de confusión y descarga del `.npz`) |
| Comparar ejecuciones | «Resultados y comparación» → Comparar ejecuciones |
| Aprendizaje tradicional | «Resultados y comparación» → Aprendizaje tradicional (`scripts/baseline_tradicional.py`) |
| Grilla de experimentos | «Resultados y comparación» → Grilla (`scripts/grilla.py`) |
| Comparación sintética de políticas | «Resultados y comparación» → Políticas (`scripts/sim_politicas.py`) |

## Abrir

Desde `phase2_hardware_semifl/`:

```powershell
python -m dashboard.server
```

Abre el navegador en `http://127.0.0.1:8765/`. El servicio solo escucha en `127.0.0.1` y no se publica en la red. No necesita Node.js ni dependencias nuevas: usa numpy, cryptography y matplotlib, como el resto del proyecto.

## Tres modos (pestañas de «Control de ejecución»)

| Pestaña | Qué hace | Cuándo usarla |
|---|---|---|
| **Semidescentralizado** | Orquestador y N peers como hilos de este proceso, con sockets reales y canal cifrado en malla (`scripts/run_semi_local.simular_semi`). Toma el dataset, el método, la política y los hiperparámetros del formulario. | Demo en una sola laptop; plan B si falla la red |
| **Demo física** | Cada PC elige su rol. **Orquestador** (PC de Bryan): lanza `master_edge.run_orquestador` con la configuración del formulario (y, si se marca, su propio peer en el 8081) y el monitor sigue la ejecución real. **Peer** (las otras PCs): lanza `worker_node.run_peer` con su ID y la IP del orquestador. **Respaldo** (otra PC, con `keys/MASTER2.key`): lanza el orquestador de respaldo MASTER2 en el 8082 (y su peer en el 8080), que toma el control si el principal cae. Con «IP del respaldo» lleno, los peers reciben `--respaldo` y «Detener orquestador» simula la **caída**: los peers siguen y se pasan al respaldo. **Solo observar**: sigue `results/<run-name>/`. Cada proceso muestra su log y se puede detener. | Demo en las PCs |
| **CenFL** | El coordinador fijo original (Adult y FedAvg), con desconexión simulada de un worker | Referencia del CenFL de la fase anterior |

Para correr el CenFL con los datasets nuevos, usa la política **Fija** en el modo Semidescentralizado: el agregador es siempre el mismo peer.

### Quién configura y qué ve cada nodo (demo física)

- **Solo el orquestador (Bryan) configura el experimento** con el formulario: dataset, IID o Dirichlet (α 0.1 / 0.5 / 1.0), método de agregación, política (y el peer de la política Fija), rondas, número de peers, hiperparámetros. El respaldo debe usar la misma configuración.
- **Cada peer solo elige su rol, su ID, las IP y el mismo dataset.** Al repartir, el orquestador le envía `experiment_info` con toda la configuración y la distribución global de clases.
- El panel **«Mi nodo»** de cada PC muestra:
  - lo que eligió el orquestador;
  - la **proporción** de sus datos: muestras y % del total, clases y % frente al global;
  - su **calidad**: divergencia JS frente a la distribución global, desbalance, entropía de etiquetas y filas duplicadas;
  - sus últimas rondas: si fue agregador y la accuracy local antes y después de entrenar.
- El peer lo escribe en `results/peer_status/<ID>.json` de su PC.

### Escenario de red (solo en simulación)

- **Red heterogénea:** cada peer recibe un ancho de banda log-uniforme entre `sim_bw_min` y `sim_bw_max` (sección 06), sorteado con la semilla.
- **Degradar el peer más rápido** desde la ronda R: su ancho de banda se divide por 40. Sirve para ver cómo el agente D-UCB deja de elegirlo.
- **Caída del agregador** en la ronda R: el agregador no reporta, la ronda falla, la recompensa es −1 y la política elige a otro. Requiere `round_retries ≥ 1`.

### Presets para la presentación

| Preset | Qué muestra |
|---|---|
| **Agente vs. red cambiante** | Bank, FedAvg, agente D-UCB, 5 peers, 25 rondas. En la ronda 6 cae el agregador y desde la 12 se degrada el más rápido. El agente aprende a evitar los peers lentos (tabla de r̄, N y UCB) |
| **FedAvgM y handoff** | Diabetes con α = 0.5, FedAvgM con Round-Robin. En cada cambio de agregador, la flecha naranja muestra el traspaso del momento y aparecen sus bytes |
| **AG News no IID** | AG News con α = 0.1, FedAvgM y el agente. Modelo de ~44 KB por mensaje, con ancho de banda escalado |

## Qué se ve en el monitor

- **Indicadores:** ronda, agregador actual y política, accuracy/AUC, F1, KB del plano de datos (handoff y control aparte) y peers.
- **Topología de la ronda:** orquestador (control) y peers (datos), el agregador resaltado, flechas de los updates y, con FedAvgM, el traspaso del momento. En la demo física se muestra el RTT medido en el probe.
- **Agregador por ronda:** una celda por ronda con el color de su agregador. Las rayadas son rondas fallidas y el punto naranja indica que el momento llegó.
- **Gráficas:**
  - Calidad: accuracy, F1 y AUC.
  - Duración de la ronda.
  - Recompensa de la política.
  - KB por tipo de mensaje.
  - Pérdida.
  - Participación.
- **Peers y estado del agente:** ancho de banda (o RTT), veces que agregó y, con el agente, la recompensa media descontada r̄, el conteo N y el valor UCB de cada peer.
- **Eventos:** registro, probe, `aggregator_selected`, `round_aggregated`, `aggregator_failed`, desconexiones…

Cada ejecución queda en `results/dashboard_semi_<fecha>_<id>/` (o `results/<run-name>/` en la demo física), con los mismos CSV que la consola.

### Procesos que lanza el panel

Solo se lanzan módulos del proyecto (`run_orquestador`, `run_peer`, `baseline_tradicional`, `grilla`, `sim_politicas`) con argumentos validados; nunca una línea de comandos libre. Los logs quedan en `results/_dashboard_logs/`. Al cerrar el servidor con Ctrl+C se detienen los procesos que lanzó.

Antes de la demo física cada PC necesita sus claves en malla (`common.keys --genkey/--export/--import`) y el puerto 8080 abierto; el panel avisa si faltan claves o datos.

## Formulario y exportación

- **Los cambios se guardan en el navegador.** «Descargar JSON» exporta la configuración (`schema_version: 2`).
- **Campos de la política:** `bandit_c`, `bandit_gamma` y `reward_beta`, los que implementa `common/agente_ducb.py`.
- **Al cambiar de dataset, la tasa de aprendizaje se ajusta a la recomendada:** 1.0 en AG News, 0.1 en los tabulares.

## API local

| Método | Ruta | Uso |
|---|---|---|
| `GET` | `/api/status` | Estado y métricas de la ejecución actual |
| `GET` | `/api/results` | Ejecuciones en `results/` (para el modo Demo física) |
| `POST` | `/api/runs` | `{"architecture": "semi", "config": {...}, "network": {...}}`. Sin `architecture`, ejecuta el CenFL original |
| `POST` | `/api/watch` | `{"run": "<run-name>"}`: observar una carpeta de resultados |
| `POST` | `/api/watch/stop` | Dejar de observar |
| `POST` | `/api/process/start` | `{"kind": "orquestador", "config": {...}, "run_name": "...", "peer": {...}}`, `{"kind": "peer", "peer": {"id", "master", "dataset"}}` o `{"kind": "baseline" \| "grilla" \| "politicas", "options": {...}}` |
| `POST` | `/api/process/stop` | `{"name": "orquestador" \| "peer_<ID>" \| ...}` |
| `POST` | `/api/compare` | `{"runs": [...]}`: métricas finales y series por ronda de hasta 8 ejecuciones |
| `GET` | `/api/experiments` | Línea base, grillas y comparación de políticas encontradas en `results/` |
| `GET` | `/api/environment` | IP de LAN, claves locales (solo IDs) y datasets disponibles |
| `GET` | `/api/download?run=&file=` | Descarga de `summary.json`, CSV, el modelo `checkpoints/latest.npz` o gráficas `plots/*.png` |

Tests: `python -m pytest -q tests/test_dashboard_server.py`.
