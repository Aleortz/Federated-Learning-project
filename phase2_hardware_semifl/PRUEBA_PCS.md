# Prueba entre PCs: FL semidescentralizado (5 nodos + orquestador de respaldo)

Mismo Wi-Fi. Todos los comandos se corren **desde `phase2_hardware_semifl/`**.

| Rol | PC | Puertos (TCP de entrada) |
|---|---|---|
| Orquestador principal (MASTER) + peer BRYAN | Bryan | 8080 (orquestador), 8081 (peer) |
| Orquestador de respaldo (MASTER2) + su peer | `<PC_RESPALDO>` (uno de los 4) | 8080 (peer), 8082 (respaldo) |
| Peers ALEJO, Cristian, David, Erick | cada uno la suya | 8080 |

Los IDs distinguen mayúsculas: `ALEJO`, `BRYAN`, `Cristian`, `David`, `Erick`.

---

## Fase 0: preparación (cada uno en su PC, antes de juntarse)

```
git pull                                   # todos en el MISMO commit
pip install -r requirements.txt
```

**Clave del respaldo** (solo en `<PC_RESPALDO>`):
```
python -m common.keys --genkey MASTER2
python -m common.keys --export MASTER2.pub        # pasar este archivo a Bryan
```
Bryan agrega esa línea a `claves_malla.txt` y lo reenvía. **Todos** hacen:
```
python -m common.keys --import claves_malla.txt
```

**Firewall** (PowerShell **como administrador**):
```
# todos
New-NetFirewallRule -DisplayName "SFL 8080" -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow
# Bryan, además
New-NetFirewallRule -DisplayName "SFL 8081" -Direction Inbound -Protocol TCP -LocalPort 8081 -Action Allow
# <PC_RESPALDO>, además
New-NetFirewallRule -DisplayName "SFL 8082" -Direction Inbound -Protocol TCP -LocalPort 8082 -Action Allow
```
El Wi-Fi debe estar como red **Privada** en Windows: en la red Pública, el firewall bloquea más.

## Fase 1: verificación (ya juntos, ~10 min)

1. Cada uno corre y **lee en voz alta** el commit, las huellas y la huella del dataset:
   ```
   python -m scripts.verificar_nodo --id <TU_ID>
   ```
   Tiene que salir `TODO OK`, con el **mismo** commit, las **mismas** huellas de claves (7) y la **misma** huella del dataset (`9aa16bba…` para Adult, seed 42) en todas las PCs. Cada uno anota su IP del Wi-Fi.

2. Prueba de firewall cruzada. Cada PC deja corriendo:
   ```
   python -m scripts.verificar_nodo --id <TU_ID> --escuchar 8080
   ```
   y desde otra terminal prueba a **todos** los demás:
   ```
   python -m scripts.verificar_nodo --id <TU_ID> --conectar <IP1>:8080 <IP2>:8080 <IP3>:8080 <IP4>:8080
   ```
   Todo debe salir `[OK]`. Si nada pasa entre PCs, la red aísla los equipos: **plan B, hotspot de un celular**, y se repite con las IP nuevas.

## Fase 2: prueba de humo (5 rondas)

**Bryan**, terminal 1 (orquestador):
```
python -m master_edge.run_orquestador --n-clients 5 --policy rr --rounds 5 --round-timeout 30 --run-name pc_humo
```
**Bryan**, terminal 2 (su peer):
```
python -m worker_node.run_peer --id BRYAN --master <IP_BRYAN> --listen 8081 --advertise <IP_BRYAN>
```
**Los otros 4**:
```
python -m worker_node.run_peer --id <TU_ID> --master <IP_BRYAN> --advertise <TU_IP>
```
Debe terminar con 5 rondas agregadas y **5 agregadores distintos** (Round-Robin). Al final los peers reciben `fin` y salen solos. **Después de cada experimento hay que volver a lanzar los 5 peers.**

Si falla, revisar `results/pc_humo/events.csv` (en la PC de Bryan) y la tabla de problemas de `GUIA_SEMI.md`.

## Fase 3: experimentos (resultados preliminares)

Peers igual que en la fase 2. Solo cambia el comando del orquestador:

| # | Qué mide | Orquestador (Bryan) |
|---|---|---|
| E1 | Round-Robin, IID | `--n-clients 5 --policy rr --rounds 20 --round-timeout 30 --run-name pc_rr` |
| E2 | Lotería, IID | `--n-clients 5 --policy lottery --rounds 20 --round-timeout 30 --run-name pc_lottery` |
| E3 | Agente D-UCB, IID | `--n-clients 5 --policy bandit --rounds 20 --round-timeout 30 --run-name pc_bandit` |
| E4 | Agente, non-IID α = 1.0 | `... --policy bandit --scheme noniid --alpha 1.0 --run-name pc_bandit_a1` |
| E5 | Agente, non-IID α = 0.1 | `... --policy bandit --scheme noniid --alpha 0.1 --run-name pc_bandit_a01` |
| E6 | Caída del agregador | `--n-clients 5 --policy rr --rounds 20 --round-timeout 30 --run-name pc_fallo_agr`, y **un** peer agrega `--sim-fallo-ronda 5` a su `run_peer`: la primera vez que le toque agregar desde la ronda 5 "se cae". Con Round-Robin el turno le llega seguro. |

(prefijo de todos: `python -m master_edge.run_orquestador`). Los peers **no** necesitan `--scheme` ni `--alpha`, porque la partición la manda el orquestador. Si se usa otro dataset (`--dataset bank`), los peers también llevan `--dataset bank`.

## Fase 4: caída del orquestador (respaldo)

1. **`<PC_RESPALDO>`**, terminal extra, con los **mismos** argumentos de experimento que el principal:
   ```
   python -m master_edge.run_orquestador --n-clients 5 --policy bandit --rounds 20 --round-timeout 30 --run-name pc_caida_orq --id MASTER2 --port 8082 --respaldo-de <IP_BRYAN>:8080
   ```
2. **Bryan**, orquestador: `... --policy bandit --rounds 20 --round-timeout 30 --run-name pc_caida_orq`
3. **Todos los peers** (incluido el de Bryan) agregan `--respaldo <IP_RESPALDO>:8082`.
4. Hacia la ronda 8, **Bryan cierra el orquestador** (Ctrl+C o cerrar la terminal).
5. Unos 10 s después, el respaldo muestra `primary_lost → takeover → resumed` y los 5 `reconnected`, y sigue hasta completar las 20 rondas.

Evidencia: `results/pc_caida_orq/` en la PC de Bryan (hasta la caída) y `results/pc_caida_orq/` en `<PC_RESPALDO>` (desde la toma de control: `events.csv`, `policy_trace.csv`, donde la N del agente **no** arranca en cero).

## Fase 5: tabla de resultados (Bryan)

```
python -m scripts.tabla_semi pc_rr pc_lottery pc_bandit pc_bandit_a1 pc_bandit_a01 pc_fallo_agr
```
Escribe `results/tabla_semi.csv`: accuracy, F1, AUC, tiempo medio de ronda, bytes de datos y de control, cambios de agregador, veces que cada peer agregó y rondas fallidas. Las gráficas por corrida están en `results/<run>/plots/`.

## Alternativa: todo desde el dashboard

Cada uno abre **su propio** panel (solo escucha en su PC):
```
python -m dashboard.server
```
En «Control de ejecución», pestaña **Demo física**:

| Quién | Rol | Campos |
|---|---|---|
| Bryan | **Orquestador** | Run-name; IP de esta PC; IP del respaldo (si hay); Mi ID `BRYAN`; «Lanzar también mi peer». Dataset, método, política, α y rondas, en el formulario de abajo |
| PC del respaldo | **Respaldo** | El **mismo** run-name y formulario que Bryan; IP del orquestador principal (la de Bryan); IP de esta PC; Mi ID; «Lanzar también mi peer» |
| Los demás | **Peer** | IP del orquestador (la de Bryan); IP de esta PC; IP del respaldo (si hay); Mi ID |

Orden: Respaldo → Orquestador → Peers. Para la caída del orquestador, Bryan pulsa **Detener orquestador**. Con «IP del respaldo» lleno, solo se detiene el orquestador: su peer sigue y todos se pasan al respaldo. Para cada experimento nuevo, cada uno vuelve a pulsar su botón.

## Qué anotar durante la prueba

- IP de cada PC y en qué PC quedó el respaldo.
- Cualquier error y cómo se resolvió (sirve para la sección "Dificultades" de la presentación).
- Hora y ronda en que se cerró el orquestador en la fase 4.
