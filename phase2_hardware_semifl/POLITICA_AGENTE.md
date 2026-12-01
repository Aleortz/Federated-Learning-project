# Tercera política: agente D-UCB para elegir el agregador

Propuesta del equipo. Round-Robin y Lotería ignoran la red; el agente **aprende** qué peer conviene como agregador a partir de lo que mide en cada ronda, y **olvida** lo viejo para adaptarse cuando la red cambia.

## Formulación

Bandit de K brazos (un brazo por peer). En la ronda *t* el agente elige el agregador *a_t*; al cerrar la ronda el orquestador mide la recompensa:

```
r_t = −T_t / T_ref − β · f_t        si el agregador envió round_report a tiempo
r_t = −1                            si falló (no llegó antes del deadline)
recortada a [−1, 0]
```

- **T_t**: tiempo de ronda (de `round_plan` a `round_report`); **T_ref**: el deadline.
- **f_t**: cuota reciente del peer como agregador (N_k / Σ N_j). Con β > 0 reparte la carga y no agota siempre al mismo peer.
- Es **miope**: maximiza la recompensa inmediata, porque la elección de hoy casi no cambia el estado futuro. *(El "γ = 0" de aprendizaje por refuerzo, descuento del futuro, no es el γ de abajo.)*

**Discounted UCB** (Garivier y Moulines, 2011): en cada ronda todo lo observado pesa γ veces menos.

```
N_k = Σ_s γ^(t−s) · 1[a_s = k]                    conteo descontado
r̄_k = (1/N_k) · Σ_s γ^(t−s) · r_s · 1[a_s = k]    recompensa media descontada
a_t = argmax_k  r̄_k + c · √( ln(Σ_j N_j) / N_k )
```

Primero prueba cada peer una vez y luego explota y explora. Un peer que deja de elegirse ve decaer su N_k, su bono crece y el agente lo vuelve a probar: así detecta peers que se recuperan.

| Hiperparámetro | Valor | Significado |
|---|---|---|
| c | 0.05 | exploración (las recompensas viven en [−1, 0]) |
| γ | 0.95 | memoria ≈ 1/(1−γ) = 20 rondas; γ = 1 es UCB1 sin olvido |
| β | 0.1 | equidad (0 la desactiva) |

c y γ salen de un barrido en el entorno sintético. El análisis de sensibilidad completo queda para la entrega final.

## Por qué D-UCB

- **La red es dinámica** (Wi-Fi, laptops que se cargan o se desconectan): un UCB sin olvido arrastra observaciones viejas y se queda pegado a un peer que ya se degradó.
- **Determinista**: misma secuencia de recompensas, mismas decisiones. Se puede depurar y reproducir.
- **Liviano e interpretable**: dos números por peer (N_k, S_k); la traza (`policy_trace`) muestra por qué eligió a cada uno.
- Descartados: **Thompson Sampling** (recompensas continuas: habría que justificar un prior gaussiano) y **UCB con ventana deslizante** (equivalente en idea, pero exige guardar la ventana; el descuento usa memoria O(K)).

## Resultados preliminares (entorno sintético, sin red)

`python -m scripts.sim_politicas`: 10 peers, 50 rondas, 20 semillas. Perfiles de red con semilla (ancho de banda log-uniforme de 1 a 100 Mbps, latencia y probabilidad de caída); en la ronda 20 el mejor peer se degrada y otro mejora; de la 25 a la 29 un peer se cae.

| Política | Regret acumulado | Tiempo total simulado (s) |
|---|---|---|
| Round-Robin | 11.4 ± 2.4 | 460 ± 116 |
| Lotería | 11.7 ± 3.1 | 458 ± 134 |
| UCB1 (sin olvido) | 5.8 ± 1.4 | 294 ± 95 |
| **D-UCB (agente)** | **6.0 ± 1.3** | **306 ± 90** |

- El agente reduce el regret a la mitad y el tiempo de comunicación en un tercio frente a RR y Lotería.
- **En este escenario el olvido no le gana a UCB1**: la degradación incluye caídas (r = −1), que hunden rápido la media del peer malo también en UCB1. Donde D-UCB sí se distingue es cuando un peer se degrada **sin caerse**: en las 50 rondas después del cambio, D-UCB lo elige unas 3 veces y UCB1 unas 36 (`tests/test_politicas.py::test_se_readapta_cuando_el_mejor_se_degrada`).
- **Limitación observada**: con 10 peers, 50 rondas y poca exploración, el agente no siempre **redescubre** a un peer que *mejora* (`plots/elecciones_ducb.png`). Mejora propuesta: usar la telemetría (ancho de banda y latencia medidos) como información previa.
- Cambia de agregador a menudo (~39 de 50 rondas, contando las 10 de exploración). Con FedAvgM cada cambio cuesta un `state_handoff`; hay que meter ese costo en la recompensa.

**Sobre la malla cifrada real** (`python -m scripts.demo_malla`, 5 peers, 20 rondas, una corrida): el agente tardó 12.5 s en total frente a 17.4 s de Round-Robin; tras degradarse el peer más rápido (ronda 11) pasó a elegir otro.

## Integración con el orquestador

```python
from common.politicas import desde_config        # usa cfg.policy, cfg.bandit_c, cfg.bandit_gamma
from common.agente_ducb import recompensa

pol = desde_config(cfg)
a = pol.seleccionar(disponibles, telemetria)          # antes de enviar round_plan
...
r = recompensa(t_ronda, cfg.round_timeout, fallo=sin_round_report,
               cuota=pol.cuota(a) if hasattr(pol, "cuota") else 0.0, beta=cfg.reward_beta)
pol.actualizar(a, r)
pol.traza[-1]                                         # fila para policy_trace.csv (solo el bandit)
pol.estado() / pol.cargar(estado)                     # checkpoints
```

Configuración nueva en `common/fl_config.py`: `policy` (rr | lottery | bandit | fixed), `bandit_c`, `bandit_gamma`, `reward_beta`. **Cambio de contrato respecto del PDF (sección 14.2)**: `bandit_window` se reemplaza por `bandit_gamma`, y `reward_l1…l4` por `reward_beta` (el término de bytes λ3 queda fuera porque, con un mismo modelo, los bytes de una ronda casi no dependen de quién agregue; el de Δacc, λ1, ya estaba desactivado).

| Archivo | Contenido |
|---|---|
| `common/agente_ducb.py` | `BanditDUCB` y `recompensa` |
| `common/politicas.py` | Interfaz `Politica`, RR, Lotería, Fija, `crear_politica`, `desde_config` |
| `common/entorno_red.py` | Entorno de red sintético y dinámico para evaluar sin sockets |
| `scripts/sim_politicas.py` | Comparación → `results/politicas/` (CSV, `policy_trace.csv`, gráficas) |
| `tests/test_politicas.py` | RR en orden, Lotería reproducible, convergencia, readaptación, exploración, checkpoints |
