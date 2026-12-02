# Panel de diseño semidescentralizado

Panel estático para explorar y exportar parámetros del documento `Diseno_Sistema_FL_Semidescentralizado.pdf`.
Está inspirado en el estilo editorial, los controles de análisis y las tarjetas de métricas del dashboard
de referencia `GRAFO-ML/dashboard-reference`.

## Abrir

Desde `phase2_hardware_semifl/`, inicia el dashboard y el monitor local con:

```powershell
python -m dashboard.server
```

El servidor abre el navegador en `http://127.0.0.1:8765/`. Si prefieres abrirlo manualmente,
usa esa dirección mientras el servidor siga activo. El servicio solo escucha en `127.0.0.1`;
no se publica en la red.

## Uso

- Cambia el modo entre simulación local (10 peers, 50 rondas) y demo física (5 peers, 30 rondas).
- Ajusta dataset, partición, entrenamiento, agregación, política, recompensa, red y tolerancia a fallos.
- Revisa el resumen de peers, rondas, datos, agregación y entrenamiento; despliega el JSON solo cuando lo necesites.
- Exporta, importa o copia una configuración. El borrador se guarda en el almacenamiento local del navegador.
- Restablece los valores propuestos en el diseño con el botón al pie del formulario.
- Ejecuta el CenFL actual (Adult + FedAvg + coordinador fijo) y sigue accuracy, F1, loss, participación,
  conexiones y eventos mediante sondeo local de sus CSV.
- Programa una caída `offline` simulada para un peer: el monitor registra desconexión, reconexión y
  recuperación de participación. No deshabilita la tarjeta de red.

Para probar el monitor, pulsa **Cargar preset CenFL**, activa **Simular caída y reconexión de un peer** si
quieres, y pulsa **Iniciar ejecución**. Cada inicio usa una semilla y añade una carpeta nueva en
`results/dashboard_<fecha>_<id>/`; los resultados anteriores no se sobrescriben.

El monitor necesita Python y las dependencias de ejecución del proyecto (`numpy`, `cryptography` y
`matplotlib`). No necesita Node.js ni servicios externos. La configuración y los resultados permanecen
en el equipo local.

Los valores iniciales siguen la grilla de experimentos de la propuesta: Bank Marketing, Dirichlet
non-IID con α = 0.5, FedAvg, Round-Robin y semilla 42. Las opciones de α y épocas se limitan a
los valores indicados en el diseño. La recompensa, el bandit y los parámetros de FedProx/FedAvgM
siguen sus valores por defecto documentados.

## Alcance de la exportación

El JSON describe el esquema de configuración propuesto (incluye `schema_version: 1` y los campos
nuevos de las secciones 14.2 y 14.3 del PDF). **Todavía no es un archivo ejecutable con el
`FLConfig` actual**: el CenFL centralizado no reconoce los nuevos campos ni implementa el
orquestador semidescentralizado, los nuevos datasets, las políticas o los métodos adicionales.
El botón de ejecución usa solo los campos compatibles del CenFL actual y no consume el JSON de diseño.
La demo de cinco PCs y la monitorización de desconexiones físicas requieren ejecutar los peers reales;
este panel solo simula caídas en la ejecución local.
