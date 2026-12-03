# Métodos de agregación, datasets y experimentos

Complementa `GUIA_SEMI.md` (arquitectura, malla y políticas). Todos los comandos se ejecutan **desde `phase2_hardware_semifl/`**.

## 1. Qué se agregó

| Componente | Archivos | Resumen |
|---|---|---|
| Datasets | `common/datasets.py`, `data/*.csv` | Bank Marketing, Diabetes 012 y AG News, además de Adult. Carga determinista y huella igual en todas las PCs |
| Modelo multiclase | `common/model.py` | `SoftmaxModel` para Diabetes (3 clases) y AG News (4). Con 2 clases se sigue usando la logística de siempre |
| Métrica AUC | `common/metrics.py` | `auc_macro` (uno contra resto en multiclase). Se registra en `test_auc_macro` |
| FedProx | `common/model.py`, `worker_node/logistic_model.py` | Término proximal μ en el entrenamiento local; μ viaja en el `round_plan` |
| FedAvgM | `common/aggregation.py`, `worker_node/peer.py` | Momento en el agregador y `state_handoff` cuando cambia el agregador |
| Orquestador y peers | `master_edge/orquestador.py`, `worker_node/peer.py`, `run_*.py` | `--dataset`, `--method` y columnas nuevas en los CSV |
| Línea base | `scripts/baseline_tradicional.py` | Aprendizaje tradicional (centralizado) por dataset |
| Grilla | `scripts/grilla.py` | dataset × método × política × α × semilla, con CSV unificado y gráficas |
| Tests | `tests/test_metodos_datasets.py` | 16 tests nuevos (la suite completa da 107 pasados y 1 omitido) |

## 2. Datasets

| `--dataset` | Archivo en `data/` | Filas | Clases | Modelo | Preprocesamiento |
|---|---|---|---|---|---|
| `bank` | `bank-additional-full.csv` | 41 188 | 2 (no/yes, 11 % yes) | Logística | One-hot de categóricas; estandarización con estadísticas de train; **se quita `duration`** (se conoce después de la llamada y filtraría la etiqueta); `pdays = 999` pasa a un indicador `sin_contacto_previo` |
| `diabetes` | `diabetes_012_health_indicators_BRFSS2015.csv` | 253 680 | 3 (sin diabetes 84 %, prediabetes 2 %, diabetes 14 %) | Softmax | Estandarización de BMI, GenHlth, MentHlth, PhysHlth, Age, Education e Income; el resto ya es binario |
| `agnews` | `agnews_train.csv` | 30 000 de 120 000 | 4, balanceadas | Softmax | Título + descripción, unigramas y bigramas con **hashing crc32** a 2 048 columnas, log(1 + tf) y norma L2 |
| `adult` | `adult.csv` | 32 561 | 2 | Logística | El del CenFL |

- **Los CSV se suben al repositorio** para que todas las PCs tengan el mismo archivo. Si el archivo difiere, la huella no coincide y el orquestador rechaza el registro.
- **AG News usa una submuestra estratificada** de 30 000 noticias (`--max-rows`, 0 = todas) guardada en float32. Las 120 000 completas con 2 048 columnas ocupan unos 2 GB de RAM.
- **El hashing usa `zlib.crc32` y no `hash()`.** `hash()` cambia entre procesos de Python y cada PC tendría otras columnas. Hay un test que lo verifica en un proceso aparte.
- **Splits iguales en todos los datasets:** semilla 42, validación 10 %, test 20 %, estratificados. Solo el split de entrenamiento se reparte entre los peers.

**Tamaño del modelo y del mensaje:**

| Dataset | Parámetros | Mensaje (float32/base64) |
|---|---|---|
| Bank | 64 | ~0.4 KB |
| Diabetes | 66 | ~0.4 KB |
| AG News | 8 196 | ~44 KB |

Con FedAvgM, el `state_handoff` de AG News pesa lo mismo que el modelo (otros ~44 KB). El transporte de Bryan trocea lo que pase de 60 KB.

**Tasa de aprendizaje recomendada** (`datasets.LR_RECOMENDADO`): 0.1 para los tabulares y 1.0 para AG News. Los rasgos de texto tienen norma 1 y necesitan pasos más grandes. La grilla y la línea base la usan automáticamente; en `run_orquestador` hay que pasar `--lr 1.0` con AG News.

## 3. Métodos de agregación (`--method`)

| Método | Dónde corrige | Qué cambia en el código | Costo extra de comunicación |
|---|---|---|---|
| `fedavg` | No corrige (línea base) | El agregador promedia ponderando por n_k | Ninguno |
| `fedprox` | En el cliente | Cada peer minimiza F_k(w) + (μ/2)‖w − w_t‖²; el gradiente suma μ(w − w_t). El agregador promedia igual que en FedAvg | Ninguno |
| `fedavgm` | En el servidor | Δ = w_t − FedAvg; v = βv + Δ; w_{t+1} = w_t − η_s·v. El momento v vive en el agregador de turno | `state_handoff` cada vez que cambia el agregador |

Opciones (en `fl_config`; también como `SFL_*` y JSON):

| Flag | Defecto | Uso |
|---|---|---|
| `--mu` | 0.01 | FedProx; se envía como 0 si el método no es fedprox |
| `--server-momentum` | 0.9 | β de FedAvgM |
| `--server-lr` | 1.0 | η_s de FedAvgM |
| `--momentum-handoff` | `transfer` | `transfer`: el agregador anterior pasa v al nuevo. `reset`: el nuevo arranca con v = 0 |
| `--handoff-timeout` | 5 | Segundos que el nuevo agregador espera el `state_handoff` |

### FedAvgM en el semidescentralizado (`state_handoff`)

1. **Quién tiene el momento:** el orquestador anota como `state_holder` al último agregador que agregó con éxito, y lo envía en cada `round_plan`.
2. **Si el agregador nuevo es otro peer:** el holder le envía `{"type": "state_handoff", "round", "version", "state": {vW, vb}}` directo, antes de entrenar.
3. **Qué registra el agregador en la columna `handoff`:**

| Valor | Significado |
|---|---|
| `received` | Llegó el momento a tiempo |
| `local` | Él mismo era el holder |
| `first` | Primera ronda, todavía no hay momento |
| `reset` | Variante `reset` |
| `lost` | No llegó en `handoff_timeout`, o venía vacío; arranca con v = 0 |

4. **Costo:** los bytes del handoff quedan en `bytes_handoff` y se suman al plano de datos. El tiempo que tarda forma parte de la duración de la ronda, y por eso entra en la **recompensa del agente D-UCB** (r = −T/T_ref …): con FedAvgM, cambiar de agregador cuesta.
5. **FedAvg y FedProx no tienen estado:** el resultado es el mismo sin importar quién agregue (sección 3.4 del PDF).

## 4. Cómo correrlo

### Simulación local (una PC)

```powershell
python -m scripts.run_semi_local --dataset bank --method fedprox --mu 0.1 --scheme noniid --alpha 0.1 --min-js 0
python -m scripts.run_semi_local --dataset diabetes --method fedavgm --policy bandit --heterogeneo
python -m scripts.run_semi_local --dataset agnews --lr 1.0 --method fedavgm --momentum-handoff reset --heterogeneo
```

### Las 5 PCs

**Todas deben usar el mismo `--dataset`** (y en AG News, el mismo `--hash-dim` y `--max-rows`). Si no, el registro se rechaza por huella o por `n_features/n_classes`.

```powershell
# PC de Bryan
python -m master_edge.run_orquestador --n-clients 5 --dataset bank --method fedavgm --policy bandit --rounds 30 --run-name bank_avgm_bandit
python -m worker_node.run_peer --id BRYAN --master <IP_BRYAN> --listen 8081 --advertise <IP_BRYAN> --dataset bank
# Las otras 4 PCs
python -m worker_node.run_peer --id Erick --master <IP_BRYAN> --dataset bank
```

### Línea base de aprendizaje tradicional

```powershell
python -m scripts.baseline_tradicional                      # bank, diabetes y agnews, 30 épocas
python -m scripts.baseline_tradicional --seeds 1 2 3
```

Usa 30 épocas = 30 rondas × 1 época local, así cada muestra se ve las mismas veces que en el FL. La salida va a `results/baseline_tradicional/` (`resumen.csv`, `curvas.csv` y `plots/`).

### Grilla de experimentos

```powershell
python -m scripts.grilla --rapida                    # prueba: bank, 10 rondas (~1 min)
python -m scripts.grilla                             # 3 datasets x 3 métodos x 3 políticas x (IID + α 0.1/0.5/1.0)
python -m scripts.grilla --datasets agnews --seeds 1 2 3    # repartir por dataset entre integrantes
python -m scripts.grilla --solo-graficos             # rehacer resumen y gráficas
```

- **Es reanudable:** si se corta, se vuelve a lanzar y salta lo que ya está en `results/grilla/resultados.csv`.
- **Red heterogénea con semilla:** cada peer recibe un ancho de banda simulado, escalado al tamaño del modelo. Así las políticas se diferencian en comunicación y la comparación entre ellas es justa con la misma semilla.
- **Barrido de α:** usa `min_js = 0` y reporta la heterogeneidad (`js_media`) en lugar de exigirla.
- **Duración con 1 semilla:** unos 25 a 30 minutos en una laptop (bank ~4 s por corrida, diabetes ~10 s, AG News ~25 s).
- **Para repartir las semillas o los datasets entre varios:** cada uno corre su parte con su propio `--out` y después se concatenan los `resultados.csv`.

## 5. Columnas nuevas en `results/<run>/global_metrics.csv`

`dataset`, `test_auc_macro`, `bytes_handoff`, `state_holder` y `handoff`. Además, `method` ahora es el real; antes siempre decía fedavg.

`summary.json` agrega `dataset`, `method`, `alpha`, `final_test_auc_macro`, `handoffs` (cuántos de cada tipo) y `bytes_handoff_total`.

## 6. Resultados preliminares y cómo leerlos

**Línea base de aprendizaje tradicional** (30 épocas, semilla 42, test):

| Dataset | Accuracy | F1 macro | AUC macro |
|---|---|---|---|
| Bank | 0.899 | 0.636 | 0.784 |
| Diabetes | 0.844 | 0.418 | 0.778 |
| AG News | 0.780 | 0.781 | 0.939 |

**Grilla completa con 1 semilla** (42): 108 corridas, 5 peers, 30 rondas, red heterogénea simulada, 0 rondas fallidas. Se corre con `python -m scripts.grilla`; la salida queda en `results/grilla/`. F1 macro en test, promediando las tres políticas:

| Dataset | Distribución | FedAvg | FedProx (μ = 0.01) | FedAvgM (β = 0.9) |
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

Comunicación por política, promediando métodos y distribuciones:

| Dataset | Política | Tiempo simulado | Cambios de agregador (de 29) | Handoff de FedAvgM |
|---|---|---|---|---|
| AG News | Round-Robin | 28.7 s | 29.0 | 1 274 KB |
| AG News | Lotería | 27.4 s | 21.0 | 922 KB |
| AG News | **D-UCB** | **26.1 s** | 26.8 | 1 120 KB |
| Bank | Round-Robin / Lotería / D-UCB | 5.1 / 4.9 / **4.4** s | 29 / 21 / 27.6 | 16 / 12 / 15 KB |

Cómo leerlo:

- **FedAvgM es el que más aporta con datos no IID en AG News:** con α = 0.1 sube el F1 de 0.43 a 0.61 frente a FedAvg. El momento del servidor suaviza las actualizaciones contradictorias de clientes con pocas clases. Su costo es el `state_handoff`, unos 44 KB en cada cambio de agregador (1.3 MB en 30 rondas con Round-Robin).
- **Con FedAvg y FedProx la precisión no depende de la política,** porque el promedio no depende de quién lo calcula. Las políticas se comparan por tiempo, bytes, cambios de agregador y rondas fallidas (`<dataset>_politicas.png`). El agente D-UCB es el más rápido en los tres datasets.
- **La Lotería cambia menos de agregador** (repite al azar), por eso transfiere menos momento. No es mérito de la política: no mira la red.
- **Con α = 0.1, Bank y Diabetes colapsan a la clase mayoritaria:** accuracy = proporción de la clase mayoritaria y F1 macro ≈ 0.47 en Bank y ≈ 0.31 en Diabetes. Hay clientes con una sola clase y el promedio se inclina hacia "no". Por eso se reportan **F1 macro y AUC**: el AUC (0.77 a 0.78) muestra que el modelo sigue ordenando bien los casos, aunque el umbral 0.5 no detecte la clase minoritaria.
- **FedProx con μ = 0.01 y 1 época local casi no cambia nada:** el término proximal es chico y con 1 época el *client drift* es moderado. Empieza a notarse con más épocas locales y μ grande (`--local-epochs 5 --mu 1.0`: en Bank con α = 0.5, el F1 sube de 0.544 a 0.588). Es un análisis de sensibilidad para la entrega final.
- **Límites:** es una sola semilla, sin barras de error, y la red es simulada.

## 7. Pendiente para la entrega final

- Correr la grilla con 3 semillas y armar las tablas del artículo con media ± desviación.
- Análisis de sensibilidad: μ ∈ {0.001, 0.01, 0.1, 1}, épocas locales {1, 5}, β ∈ {0.7, 0.9}, `transfer` vs `reset`.
- Demo en las 5 PCs con un dataset nuevo (Bank es el más liviano).
- El dashboard de Alejo todavía ejecuta solo el CenFL; se puede conectar a `scripts/run_semi_local.py`.
