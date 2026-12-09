# Avance del examen final: Aprendizaje Federado semidescentralizado

**Repositorio:** `Aleortz/Federated-Learning-project`, rama `main` · **Código:** `phase2_hardware_semifl/` · **Fecha:** diciembre 2026

Este documento reúne lo que pidió el profesor, lo que hicimos, por qué lo hicimos así y cómo defenderlo en la revisión. Todos los integrantes deben leerlo completo.

---

## 0. Resumen ejecutivo

- **Implementado y funcionando:** el FL **semidescentralizado**. Un orquestador coordina, y en cada ronda un peer distinto, elegido por una política, hace de agregador. Todo corre sobre un canal cifrado en malla.
- **Datasets:** Bank Marketing, Diabetes CDC (3 clases) y AG News.
- **Métodos de agregación:** FedAvg, FedProx y FedAvgM. FedAvgM traspasa su momento al cambiar de agregador.
- **Políticas de selección:** Round-Robin, Lotería y nuestra propuesta, el **agente D-UCB miope**.
- **Distribución no IID:** Dirichlet con α ∈ {0.1, 0.5, 1.0}, más el escenario IID.
- **Línea base de aprendizaje tradicional** y **grilla experimental completa** (108 escenarios, 1 semilla, 0 fallos).
- **Dashboard** para ejecutar y observar todo en vivo, incluida la demo en las 5 PCs.
- **Tests:** 116 pasados y 1 omitido (el que requiere las 5 PCs físicas).

**Estimación de avance:** los 10 componentes del enunciado tienen implementación funcional y casi todos tienen resultados. Superamos con holgura el 40 %. Lo que falta es experimentación adicional (3 semillas, sensibilidad), la demo en red física y el artículo.

---

## 1. Lo que pidió el profesor y dónde está cada cosa

| Componente pedido | Estado | Evidencia (archivo o comando) |
|---|---|---|
| Datasets: selección y preprocesamiento de 3 | ✅ Completo | `common/datasets.py`, `data/*.csv` |
| Modelos: definición, hiperparámetros, configuración | ✅ Completo | `common/model.py`, `common/fl_config.py` |
| Aprendizaje tradicional: implementación y resultados | ✅ Con resultados | `python -m scripts.baseline_tradicional` |
| CenFL adaptado a los nuevos requerimientos | ✅ Funcional | `--policy fixed` (agregador fijo) con los 3 datasets y los 3 métodos; el coordinador original sigue funcionando |
| FL semidescentralizado con selección y cambio del agregador | ✅ Funcional | `master_edge/orquestador.py`, `worker_node/peer.py`, `common/malla.py` |
| Métodos de agregación: 3, con selección y justificación | ✅ Implementados | `common/aggregation.py`, `common/model.py` (FedProx) |
| Políticas: Round-Robin, Lotería y la propuesta | ✅ Implementadas | `common/politicas.py`, `common/agente_ducb.py` |
| No IID: Dirichlet y pruebas con varios α | ✅ Con pruebas | `common/particion.py`; α = 0.1 / 0.5 / 1.0 en la grilla |
| Diseño experimental: escenarios, parámetros, métricas | ✅ Definido | `scripts/grilla.py`, sección 10 |
| Resultados preliminares | ✅ Grilla completa | `results/grilla_preliminar/` (tablas y gráficas) |

| Entregable | Dónde |
|---|---|
| Código fuente | `main` en GitHub |
| Resultados preliminares (tablas y gráficas) | Sección 11 de este documento y `results/grilla_preliminar/` y `results/baseline_tradicional/` (en la PC de Erick; `results/` no se sube a git) |
| Avances y pendientes | Secciones 0, 13 y 14 |

---

## 2. Punto de partida: el CenFL de la fase anterior

- **Topología en estrella:** un servidor (master, en la PC de Bryan) y 4 workers.
- **Datos y modelo:** dataset Adult y regresión logística en numpy.
- **Canal seguro propio** (`COMUNICACION.md`):
  - Diffie-Hellman 2048 efímero.
  - ECDSA P-256 para autenticación mutua.
  - AES-256-GCM para cifrado e integridad.
  - Una clave nueva por mensaje y protección anti-replay.
- **Tolerancia a fallos:** quórum `min_clients`, timeout de ronda, reintentos acotados y reconexión.
- **Resultados con Adult:** accuracy 0.843 en IID y 0.796 en no IID con α = 0.3.

**El profesor aclaró que el CenFL por sí solo no cuenta para el 40 %.** Todo lo que sigue es nuevo.

---

## 3. Arquitectura semidescentralizada

### 3.1 Decisión: separar el plano de control del plano de datos

| Plano | Quién | Qué hace |
|---|---|---|
| **Control** | Orquestador (PC de Bryan, ID `MASTER`) | Registra a los peers, reparte las particiones (solo índices), verifica la conectividad, **ejecuta la política** que elige al agregador, envía el plan de ronda, evalúa el modelo en el test y calcula la recompensa. **No agrega.** |
| **Datos** | Los peers (las 5 PCs) | Entrenan localmente. El peer elegido levanta un servidor, recibe los updates **directamente de los demás peers**, agrega, difunde el modelo global y reporta al orquestador. |

**Alternativas descartadas:**

- **Relevo por el master:** que todo siga pasando por el servidor y solo cambie quién calcula. En la red seguiría siendo centralizado y las métricas de comunicación no mostrarían el cambio.
- **P2P puro con consenso:** elegir al agregador sin nadie fijo exige consenso distribuido. No cabía en el tiempo y complicaba la reproducibilidad.

Por eso es **semi**descentralizado: la agregación (lo costoso y sensible) está distribuida y rota, y la coordinación ligera queda en un punto conocido.

### 3.2 Flujo de una ronda

1. La política elige al agregador A_t entre los peers **listos y alcanzables por todos**.
2. El orquestador envía `round_plan` a todos: ronda, versión del modelo, agregador y su IP:puerto, participantes, método, hiperparámetros, μ de FedProx y `state_holder` de FedAvgM.
3. Con FedAvgM, si cambió el agregador, el anterior le envía su momento (`state_handoff`).
4. Cada peer entrena con el modelo global y envía su `update` **directo** a A_t. A_t también entrena y se incluye a sí mismo.
5. A_t cierra la ronda al recibir todos los updates o al vencer el timeout, agrega si hay quórum, difunde el `global` y envía `round_report` al orquestador (bytes, tiempos, quién respondió).
6. El orquestador evalúa en el test global, calcula la recompensa y actualiza la política.

### 3.3 Comunicación en malla

- **Mismo canal cifrado del CenFL:** `MasterServer` y `WorkerClient` ya aceptaban cualquier ID. Ahora cada peer es cliente y servidor a la vez (`common/malla.py`).
- **Claves en malla completa:** cada nodo conoce la clave pública de todos. Se gestionan con `common.keys --export` e `--import`.
- **Verificación previa (`probe`):** antes de la ronda 1, cada peer intenta abrir una sesión con todos los demás. Un peer al que alguien no puede llegar sigue entrenando, pero **no puede ser agregador** (evento `peer_unreachable`).
- **Límite de 65 535 B por mensaje:** el campo de longitud es uint16. Lo resolvimos serializando en float32/base64 y troceando lo que pase de 60 KB (`common/transporte.py`).
- **Contador de bytes:** separado por plano (datos y control) y por tipo de mensaje.

### 3.4 Tolerancia a fallos

| Qué pasa | Qué hace el sistema |
|---|---|
| Un peer no envía su update | El agregador agrega con los que llegaron, si hay al menos `min_clients` |
| **El agregador se cae** | El orquestador no recibe `round_report` antes del deadline. La ronda falla, el modelo no cambia, la recompensa es −1 y la política elige a otro en el reintento |
| El momento de FedAvgM no llega a tiempo | El nuevo agregador arranca con v = 0 (`handoff = lost`) |
| Un peer se reconecta | Se registra de nuevo, se sincroniza y recibe el modelo en el siguiente plan |
| Demasiadas rondas fallidas seguidas | El experimento aborta de forma controlada (`round_retries`) |

### 3.5 Seguridad y sus límites

- **Qué protege el canal:** el tránsito, con cifrado, integridad, autenticación mutua y anti-replay.
- **Qué cambia respecto del CenFL:** antes solo el master veía los pesos de cada cliente; ahora **cada peer que agrega los ve en claro**.
- **Qué queda fuera de alcance:** privacidad diferencial y agregación segura. Lo declaramos como limitación.

---

## 4. Datasets y preprocesamiento

| Dataset | Filas | Clases | Preprocesamiento | Por qué lo elegimos |
|---|---|---|---|---|
| **Bank Marketing** (UCI) | 41 188 | 2 (11 % "yes") | One-hot de categóricas; estandarización con estadísticas de train; **se quita `duration`** porque se conoce después de la llamada y filtraría la etiqueta; `pdays = 999` pasa a un indicador `sin_contacto_previo` | Tabular, binario y desbalanceado; un dominio comercial |
| **Diabetes CDC** (BRFSS 2015, versión 012) | 253 680 | 3 (84 % / 2 % / 14 %) | Estandarización de BMI, GenHlth, MentHlth, PhysHlth, Age, Education e Income | Tabular, multiclase y muy desbalanceado; usamos la versión 012 y no la 50/50, porque el desbalance es justo lo que interesa en no IID |
| **AG News** | 30 000 de 120 000 | 4, balanceadas | Título + descripción; unigramas y bigramas con **hashing crc32** a 2 048 columnas; log(1 + tf) y norma L2 | Texto, para tener una modalidad distinta. Submuestra estratificada para que quepa en la RAM de una laptop |

**Decisiones clave para defender:**

- **Los datos nunca viajan.** Cada PC tiene el CSV en `data/` y recibe solo los **índices** de su partición. Los CSV están en el repo para que el archivo sea idéntico en todas las PCs.
- **Huella del dataset:** el orquestador rechaza a un peer cuyo preprocesamiento no coincide.
- **crc32 y no `hash()`:** `hash()` de Python cambia entre procesos (PYTHONHASHSEED), así que cada PC tendría otras columnas. Hay un test que lo verifica en un proceso aparte.
- **Splits iguales en todos los datasets:** semilla 42, 70 % train, 10 % validación y 20 % test, estratificados. Solo el train se reparte entre los peers; el test es global y lo evalúa el orquestador.

---

## 5. Modelos e hiperparámetros

| Elemento | Decisión | Justificación |
|---|---|---|
| Modelo binario (Bank, Adult) | Regresión logística en numpy | La misma del CenFL, ya validada |
| Modelo multiclase (Diabetes, AG News) | **Softmax** en numpy (`SoftmaxModel`) | Generaliza la logística a C clases |
| ¿Por qué lineales? | Sin GPU, mensajes ≤ 64 KB | Corren en segundos en CPU. AG News pesa ~44 KB por mensaje (8 196 parámetros) |
| Optimizador | SGD con minibatch de 64, L2 = 1e-4 | El del CenFL |
| Tasa de aprendizaje | 0.1 en los tabulares, **1.0 en AG News** | Calibrada con el modelo centralizado; los rasgos de texto tienen norma 1 y necesitan pasos más grandes |
| Épocas locales | 1 (y 5 en la sensibilidad) | Base del diseño |
| Rondas y peers | 30 rondas y 5 peers (físico); hasta 12 en simulación | |
| AG News | `hash_dim` 2 048 | 1 024 daba 0.71 de accuracy y 2 048 da 0.78 |

---

## 6. Aprendizaje tradicional (línea base centralizada)

Mismo modelo, preprocesamiento y splits, con todo el train en un solo lugar. Usa **30 épocas = 30 rondas × 1 época local**, así cada muestra se ve las mismas veces que en el FL.

| Dataset | Accuracy | F1 macro | AUC macro |
|---|---|---|---|
| Bank | 0.899 | 0.636 | 0.784 |
| Diabetes | 0.844 | 0.418 | 0.778 |
| AG News | 0.780 | 0.781 | 0.939 |

Comando: `python -m scripts.baseline_tradicional`. La salida va a `results/baseline_tradicional/`.

---

## 7. CenFL adaptado

- **El CenFL original** (`master_edge/coordinador.py`) sigue funcionando como referencia, con Adult y FedAvg. Se ejecuta desde la pestaña CenFL del dashboard.
- **El CenFL con los requisitos nuevos** es el semidescentralizado con **`--policy fixed`**: el agregador es siempre el mismo peer. Funciona con los 3 datasets y los 3 métodos (probado con Bank: 10 rondas, accuracy 0.900).
- **Por qué así:** el CenFL queda como un caso particular de la misma arquitectura, y la comparación entre CenFL y semidescentralizado es justa, porque usan el mismo código, datos y métricas.

---

## 8. Métodos de agregación

| Método | Origen | Dónde corrige | Fórmula | Costo extra de comunicación |
|---|---|---|---|---|
| **FedAvg** | Lista del profesor | No corrige (línea base) | w_{t+1} = Σ (n_k / n) · w_k | Ninguno |
| **FedProx** | Lista del profesor | **En el cliente** | min F_k(w) + (μ/2)‖w − w_t‖²; el gradiente suma μ(w − w_t) | Ninguno |
| **FedAvgM** | **Elección del equipo** | **En el servidor** | Δ = w_t − FedAvg; v = β·v + Δ; w_{t+1} = w_t − η_s·v | `state_handoff` en cada cambio de agregador |

**Por qué estos tres:** atacan el problema no IID desde tres lugares distintos (ninguna corrección, corrección local y corrección global).

**Por qué FedAvgM como tercero:**

1. **Mejora la convergencia con datos no IID** (Hsu et al., 2019).
2. **Es el único con estado:** v vive en el agregador. En el semidescentralizado, ese estado tiene que **viajar** cuando cambia el agregador, o se pierde. Ninguno de los otros dos métodos tiene esta interacción con la arquitectura.
3. **Conecta la agregación con la política:** el traspaso cuesta tiempo, y el tiempo entra en la recompensa del agente.

**Alternativa descartada: SCAFFOLD.** Duplica la comunicación en todos los mensajes y es más complejo.

**Cómo funciona el traspaso del momento:**

- **Quién lo tiene:** el orquestador anota como `state_holder` al último agregador con éxito.
- **Qué pasa al cambiar de agregador:** el holder le envía v al nuevo antes de entrenar.
- **Qué registra el agregador** en la columna `handoff`:

| Valor | Significado |
|---|---|
| `received` | Llegó a tiempo |
| `local` | Él mismo era el holder |
| `first` | Primera ronda, todavía no hay momento |
| `reset` | Variante sin traspaso |
| `lost` | No llegó a tiempo; arranca con v = 0 |

- **Flags:**
  - `--momentum-handoff transfer|reset`
  - `--server-momentum 0.9` (β)
  - `--server-lr 1.0` (η_s)
  - `--mu 0.01` (μ de FedProx)

---

## 9. Políticas de selección del agregador

| Política | Cómo elige | ¿Aprende? |
|---|---|---|
| Round-Robin | En orden fijo por ID, saltando a los no disponibles | No |
| Lotería | Al azar uniforme, con semilla | No |
| **Agente D-UCB (propuesta)** | El mayor valor UCB, calculado sobre recompensas pasadas con descuento | **Sí** |
| Fija | Siempre el mismo peer (equivale al CenFL) | No |

### 9.1 El agente D-UCB miope (`POLITICA_AGENTE.md`)

**Formulación:** un multi-armed bandit con un brazo por peer. La acción es elegir al agregador de la ronda.

**Recompensa:**
```
r_t = −T_t / T_ref − β · cuota_t     si el agregador reportó a tiempo
r_t = −1                             si falló
recortada a [−1, 0]
```
- **T_t:** tiempo real de la ronda, de `round_plan` a `round_report`.
- **T_ref:** se calcula solo, como 4 × la mediana de las rondas recientes, acotado por el deadline.
- **cuota_t:** fracción reciente de rondas en que ese peer agregó. Con β = 0.1 evita agotar siempre al mismo.

**Discounted UCB** (Garivier y Moulines, 2011):
```
N_k = Σ γ^(t−s) · 1[a_s = k]
r̄_k = (1/N_k) · Σ γ^(t−s) · r_s · 1[a_s = k]
a_t = argmax_k  r̄_k + c · √( ln(Σ N_j) / N_k )
```
Hiperparámetros: c = 0.05, γ = 0.95 (memoria de unas 20 rondas) y β = 0.1.

**Justificación:**

- **Miope (γ_RL = 0):** elegir al agregador de hoy casi no cambia el estado futuro; lo que importa es el costo de esta ronda. Por eso no hace falta aprendizaje por refuerzo completo (Q-learning, DQN). No confundir con el γ = 0.95 del descuento, que es otro parámetro.
- **Con olvido:** la red cambia (Wi-Fi, laptops que se cargan o desconectan). Un UCB sin olvido arrastra observaciones viejas y se queda pegado a un peer degradado.
- **Determinista e interpretable:** guarda dos números por peer y `policy_trace.csv` muestra por qué eligió a cada uno.
- **Liviano:** no usa redes neuronales y corre en CPU.
- **Descartados:**
  - **Thompson Sampling:** las recompensas son continuas y habría que justificar un prior.
  - **UCB con ventana deslizante:** hace lo mismo, pero exige guardar la ventana.

**La recompensa mide tiempo y fallos, no precisión.** Con FedAvg, el modelo agregado es **el mismo sin importar quién agregue**. Si la recompensa fuera la precisión, el agente no tendría nada que aprender.

### 9.2 Resultados de las políticas

Entorno sintético (`python -m scripts.sim_politicas`): 10 peers, 50 rondas, 20 semillas, red dinámica con degradación y caídas.

| Política | Regret acumulado | Tiempo total simulado (s) |
|---|---|---|
| Round-Robin | 11.4 ± 2.4 | 460 ± 116 |
| Lotería | 11.7 ± 3.1 | 458 ± 134 |
| UCB1 (sin olvido) | 5.8 ± 1.4 | 294 ± 95 |
| **D-UCB (agente)** | **6.0 ± 1.3** | **306 ± 90** |

**El agente reduce el regret a la mitad y el tiempo en un tercio.** Cuando un peer se degrada sin caerse, D-UCB lo elige unas 3 veces en las 50 rondas siguientes, y UCB1 unas 36.

En la malla cifrada real (`scripts.demo_malla`), el agente tardó 12.5 s en total y Round-Robin 17.4 s.

---

## 10. Distribución no IID y diseño experimental

### 10.1 Dirichlet

- **Reparto por clase:** para cada clase se sortea una proporción Dir(α) entre los clientes. Un α menor da más sesgo.
- **Valores probados:** α = 0.1 (fuerte), 0.5 (intermedio), 1.0 (leve) e IID.
- **La heterogeneidad se reporta, no se exige:** se mide con la divergencia de Jensen-Shannon de cada cliente respecto de la distribución global (`js_media`). En el barrido de α usamos `min_js = 0`.
- **Con datos binarios y α = 0.1,** varios clientes quedan con una sola clase.

### 10.2 Grilla

**3 datasets × 3 métodos × 3 políticas × 4 distribuciones = 108 escenarios** (`python -m scripts.grilla`).

**Parámetros fijos:**

- 5 peers y 30 rondas.
- 1 época local.
- μ = 0.01, β = 0.9 y momento con `transfer`.
- Red heterogénea simulada con semilla, con el ancho de banda escalado al tamaño del modelo.

**Métricas:**

| Predictivas (test global) | De comunicación |
|---|---|
| Accuracy | Bytes del plano de datos (update, global, handshake) |
| F1 macro | **Bytes del traspaso del momento** |
| AUC macro (uno contra resto) | Bytes del plano de control |
| Pérdida | Tiempo de ronda y tiempo total |
| | Cambios de agregador |
| | Rondas fallidas |
| | Recompensa y regret |

**Por qué F1 y AUC, y no solo accuracy:** con datos desbalanceados, predecir siempre la clase mayoritaria da buena accuracy. El AUC no depende del umbral.

---

## 11. Resultados preliminares

Grilla completa con 1 semilla: 108 corridas y 0 fallos.

### 11.1 F1 macro en test, promediando las 3 políticas

| Dataset | Distribución | FedAvg | FedProx | FedAvgM |
|---|---|---|---|---|
| Bank | IID | 0.646 | 0.645 | 0.622 |
| Bank | α = 0.5 | 0.570 | 0.569 | **0.589** |
| Bank | α = 0.1 | 0.470 | 0.470 | 0.470 |
| Diabetes | IID | 0.392 | 0.392 | 0.384 |
| Diabetes | α = 1.0 | 0.361 | 0.360 | **0.387** |
| Diabetes | α = 0.1 | 0.305 | 0.305 | 0.307 |
| AG News | IID | 0.752 | 0.741 | **0.784** |
| AG News | α = 0.5 | 0.637 | 0.628 | **0.761** |
| AG News | α = 0.1 | 0.427 | 0.432 | **0.607** |

### 11.2 Comunicación por política, promediando métodos y distribuciones

| Dataset | Política | Tiempo simulado | Cambios de agregador (de 29) | Momento traspasado (FedAvgM) |
|---|---|---|---|---|
| AG News | Round-Robin | 28.7 s | 29.0 | 1 274 KB |
| AG News | Lotería | 27.4 s | 21.0 | 922 KB |
| AG News | **D-UCB** | **26.1 s** | 26.8 | 1 120 KB |
| Diabetes | RR / Lotería / D-UCB | 11.2 / 11.1 / **10.6** s | 29 / 21 / 28 | 16 / 12 / 16 KB |
| Bank | RR / Lotería / D-UCB | 5.1 / 4.9 / **4.4** s | 29 / 21 / 27.6 | 16 / 12 / 15 KB |

### 11.3 Conclusiones preliminares

1. **FedAvgM es el método que más aporta con datos no IID en texto.** En AG News con α = 0.1 sube el F1 de 0.43 a 0.61, y con α = 0.5 de 0.64 a 0.76. Su costo es enviar unos 44 KB de momento en cada cambio de agregador.
2. **El agente D-UCB es la política más rápida en los tres datasets.**
3. **Con FedAvg y FedProx, la precisión es igual con cualquier política.** Es lo esperado (ver la sección 15).
4. **Con α = 0.1, Bank y Diabetes colapsan a la clase mayoritaria** (F1 ≈ 0.47 y 0.31), pero el AUC se mantiene en 0.77 a 0.78. El modelo ordena bien los casos; lo que falla es el umbral de 0.5.
5. **FedProx con μ = 0.01 y 1 época local casi no cambia nada.** Con modelos lineales la pérdida es convexa y el *client drift* es moderado. Con 5 épocas y μ = 1 sí mejora (Bank con α = 0.5: F1 de 0.544 a 0.588).
6. **Límites:** una sola semilla, sin barras de error, y la red es simulada.

---

## 12. Demostración

### 12.1 Dashboard (`python -m dashboard.server` → http://127.0.0.1:8765)

| Pestaña | Uso |
|---|---|
| **Semidescentralizado** | Simulación en una laptop con sockets reales y cifrado. Presets: «agente vs. red cambiante» (cae el agregador en la ronda 6 y se degrada un peer desde la 12), «FedAvgM y handoff» y «AG News no IID» |
| **Demo física** | En la PC de Bryan, observa `results/<run-name>` mientras corre el orquestador real. También genera los comandos para las 5 PCs |
| **CenFL** | El coordinador fijo original, como referencia |

Qué se ve en el monitor:

- **Topología de la ronda:** el agregador resaltado, las flechas de los updates y, con FedAvgM, una flecha naranja con el traspaso del momento.
- **Franja de agregadores:** una celda por ronda con el color de su agregador.
- **Gráficas:** calidad (accuracy, F1, AUC), duración de ronda, recompensa y bytes.
- **Tabla de peers:** con la recompensa media r̄, el conteo N y el valor UCB de cada uno.

### 12.2 Demo en las 5 PCs

```powershell
# Bryan, terminal 1
python -m master_edge.run_orquestador --n-clients 5 --dataset bank --method fedavgm --policy bandit --rounds 15 --round-timeout 30 --run-name demo_revision
# Bryan, terminal 2
python -m worker_node.run_peer --id BRYAN --master <IP_BRYAN> --listen 8081 --advertise <IP_BRYAN> --dataset bank
# Las otras 4 PCs
python -m worker_node.run_peer --id <TU_ID> --master <IP_BRYAN> --dataset bank
```

**Requisitos:**

- Claves en malla: `common.keys --genkey`, `--export`, `--import` y `--list`.
- Puerto TCP 8080 abierto en todas las PCs, y el 8081 en la de Bryan.
- El mismo `--dataset` en todas.

**Plan B:** si falla la red, usar el hotspot de un celular. Si tampoco funciona, la demo va en una sola laptop desde el dashboard.

---

## 13. Dificultades identificadas

| Dificultad | Cómo la resolvimos |
|---|---|
| Sin GPU en las laptops | Modelos lineales en numpy |
| Mensajes de máximo 64 KB en el canal | float32/base64 y troceado de mensajes grandes |
| `hash()` de Python cambia entre procesos | Hashing con crc32 |
| El momento de FedAvgM puede llegar **antes** de que el agregador empiece | Se atribuyen todos los bytes de traspaso recibidos y aún no contados |
| Normalizar la recompensa por el deadline (30 s) con rondas de 0.2 s hace que todas las recompensas sean iguales | `T_ref` automático: 4 × la mediana reciente |
| Con FedAvg la recompensa no puede depender de la precisión | La recompensa mide tiempo y fallos |
| Dirichlet con α alto no alcanza un JS mínimo | `min_js = 0` y se reporta la JS |
| La red física no se ha probado | Ensayo pendiente; plan B con hotspot o simulación |

---

## 14. Pendiente para la entrega final

1. **Demo en las 5 PCs físicas**, con Bank.
2. **Grilla con 3 semillas** (media ± desviación), repartida por dataset entre los integrantes.
3. **El CenFL en la grilla:** `python -m scripts.grilla --policies fixed`.
4. **Análisis de sensibilidad:**
   - μ ∈ {0.001, 0.01, 0.1, 1} con 5 épocas locales.
   - β ∈ {0.7, 0.9}.
   - `transfer` contra `reset`.
   - c y γ del agente.
5. **El artículo científico.**

---

## 15. Preguntas probables y cómo responderlas

**¿Por qué la precisión es igual con Round-Robin, Lotería y el agente?**
Porque con FedAvg el promedio ponderado da el mismo resultado sin importar qué peer lo calcule. La política decide *quién* agrega, no *cómo*. Las políticas se diferencian en tiempo, bytes, cambios de agregador y robustez ante fallos. La precisión solo cambia con caídas del agregador o con FedAvgM en la variante `reset`.

**¿Qué hace "semi"descentralizado al sistema?**
La agregación está distribuida y rota entre los peers, y los modelos viajan directo entre peers. Lo único centralizado es la coordinación ligera: quién agrega, registro y evaluación.

**¿Y si el orquestador se cae?**
Está fuera del alcance de esta fase. Se reinicia desde el último checkpoint. Es el punto único de falla del plano de control, y lo reconocemos como limitación.

**¿Por qué el agente es "miope"?**
Maximiza la recompensa inmediata, porque la elección de agregador de hoy casi no altera el estado futuro del sistema. Por eso basta un bandit y no hace falta aprendizaje por refuerzo completo.

**¿Por qué D-UCB y no UCB1?**
La red es dinámica. Sin olvido, el agente se queda con un peer que ya se degradó. En el test, D-UCB elige 3 veces al peer degradado y UCB1 36 veces.

**¿Qué mide la recompensa?**
El tiempo real de la ronda normalizado, una penalización por equidad y −1 si el agregador no reporta. No mide la precisión, porque con FedAvg no depende del agregador.

**¿Por qué FedAvgM y no SCAFFOLD?**
FedAvgM tiene un estado que interactúa con la rotación del agregador; el traspaso es medible y entra en la recompensa. SCAFFOLD duplica la comunicación en todos los mensajes y es más complejo.

**¿Por qué FedProx casi no mejora?**
Usamos modelos lineales (pérdida convexa) y 1 época local, así que el *client drift* es moderado. Con 5 épocas y μ = 1 sí mejora; lo mostraremos en la sensibilidad.

**¿Por qué el F1 cae tanto con α = 0.1?**
Hay clientes con una sola clase y el promedio se inclina hacia la mayoritaria. El AUC se mantiene, así que el modelo ordena bien los casos; lo que falla es el umbral.

**¿Los datos salen de los peers?**
No. Solo viajan índices de partición (al inicio), pesos, `n` y métricas agregadas. Pero los pesos pueden filtrar información, y el agregador los ve en claro. No implementamos privacidad diferencial.

**¿Cómo se evita esperar para siempre?**
Cada ronda tiene un timeout, los reintentos están acotados y el keepalive de TCP detecta pares caídos.

**¿Cómo se garantiza que todas las PCs tengan los mismos datos?**
Los CSV están en el repo, el preprocesamiento es determinista y el hashing usa crc32. Si la huella no coincide, el orquestador rechaza el registro.

**¿Por qué no usaron redes neuronales?**
No hay GPU y los mensajes tienen un máximo de 64 KB. Con modelos lineales las conclusiones dependen de la arquitectura y no del modelo, y el CenFL ya estaba validado con ese modelo.

**¿Qué es el CenFL en su sistema?**
La política `fixed`: siempre agrega el mismo peer. Mismo código, datos y métricas, así que la comparación es directa.

---

## 16. Mapa del código (`phase2_hardware_semifl/`)

| Archivo | Qué contiene |
|---|---|
| `common/protocol.py`, `keys.py`, `config.py` | Canal seguro y claves (CenFL, Bryan) |
| `common/malla.py`, `transporte.py` | Malla entre peers y serialización con troceado (Bryan) |
| `master_edge/orquestador.py`, `run_orquestador.py` | Plano de control (Bryan; métodos y datasets: Erick) |
| `worker_node/peer.py`, `run_peer.py` | Peer y agregador; traspaso del momento de FedAvgM (Bryan / Erick) |
| `common/politicas.py`, `agente_ducb.py`, `entorno_red.py` | Políticas y agente D-UCB (Bryan) |
| `common/aggregation.py` | FedAvg, FedAvgM y validación de los updates |
| `common/model.py` | Regresión logística, softmax y término proximal de FedProx |
| `common/datasets.py`, `data/` | Los tres datasets nuevos y Adult |
| `common/particion.py`, `metrics.py` | Dirichlet, divergencia JS, F1 y AUC |
| `scripts/run_semi_local.py` | Simulación local del semidescentralizado |
| `scripts/grilla.py`, `baseline_tradicional.py`, `sim_politicas.py` | Experimentos |
| `dashboard/` | Panel (Alejo; v2 con el semidescentralizado: Erick) |
| `tests/` | 116 tests |
| `GUIA_SEMI.md`, `POLITICA_AGENTE.md`, `METODOS_Y_DATASETS.md`, `COMUNICACION.md` | Documentación |

---

## 17. Reparto de la presentación

| # | Punto que pide el profesor | Presenta | Demo |
|---|---|---|---|
| 1 | Demostración funcional | Bryan coordina; todos corren su peer | Las 5 PCs y el dashboard en la pestaña «Demo física» |
| 2 | Arquitectura semidescentralizada | Bryan | Caída del agregador: preset «agente vs. red cambiante» |
| 3 | Política propuesta (D-UCB) | Alejo | `python -m scripts.sim_politicas` y la tabla UCB del dashboard |
| 4a | Métodos de agregación | Erick | Preset «FedAvgM y handoff» |
| 4b | Datasets y no IID | David | `python -m scripts.baseline_tradicional` y la JS por α |
| 5 | Diseño experimental y resultados | Integrante 5 | Gráficas de `results/grilla_preliminar/plots` |
| 6 | Dificultades y pendientes | Integrante 5 o todos | Secciones 13 y 14 |

**Cada integrante debe poder explicar las secciones 3, 8, 9 y 15**, porque el profesor puede preguntarle a cualquiera.
