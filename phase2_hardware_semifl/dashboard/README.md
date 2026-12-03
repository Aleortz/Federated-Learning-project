# Panel del FL semidescentralizado

Panel local para configurar, ejecutar y observar el aprendizaje federado semidescentralizado. Lo inició Alejo como panel de diseño y monitor del CenFL; la versión 2 agrega la ejecución del semidescentralizado y la observación de la demo en las 5 PCs.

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
| **Demo física** | Observa `results/<run-name>/` mientras el orquestador real escribe sus CSV. También muestra los comandos para las 5 PCs, generados desde el formulario. | Demo en las 5 PCs: el panel corre **en la PC del orquestador** |
| **CenFL** | El coordinador fijo original (Adult y FedAvg), con desconexión simulada de un worker | Referencia del CenFL de la fase anterior |

Para correr el CenFL con los datasets nuevos, usa la política **Fija** en el modo Semidescentralizado: el agregador es siempre el mismo peer.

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

Tests: `python -m pytest -q tests/test_dashboard_server.py`.
