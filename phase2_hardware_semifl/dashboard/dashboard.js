'use strict';

(() => {
  const STORAGE_KEY = 'sfl.semidescentralized.dashboard.v1';
  const form = document.getElementById('config-form');
  const preview = document.getElementById('json-preview');
  const validationIndicator = document.getElementById('validation-indicator');
  const validationMessage = document.getElementById('validation-message');
  const actionMessage = document.getElementById('action-message');
  const downloadButton = document.getElementById('download-button');
  const copyButton = document.getElementById('copy-button');
  const importInput = document.getElementById('import-file');
  const backendIndicator = document.getElementById('backend-indicator');
  const backendLabel = document.getElementById('backend-label');
  const startRunButton = document.getElementById('start-run-button');
  const runStatusBadge = document.getElementById('run-status-badge');
  const runMessage = document.getElementById('run-message');
  const dropToggle = document.getElementById('simulate-drop');
  let backendAvailable = false;
  let liveRunStatus = 'idle';
  const numberFields = new Set([
    'n_clients',
    'rounds',
    'n_seeds',
    'min_clients',
    'seed',
    'alpha',
    'val_frac',
    'test_frac',
    'min_js',
    'min_partition_size',
    'local_epochs',
    'batch_size',
    'lr',
    'l2',
    'hash_dim',
    'mu',
    'server_momentum',
    'server_lr',
    'policy_seed',
    'bandit_c',
    'bandit_window',
    'reward_l1',
    'reward_l2',
    'reward_l3',
    'reward_l4',
    'round_timeout',
    'connect_timeout',
    'round_retries',
    'retry_interval',
    'reconnect_interval',
    'handoff_timeout',
    'round_delay',
    'listen_port',
    'sim_bw_min',
    'sim_bw_max',
    'sim_drop_max',
  ]);
  const importedFields = new Set([
    'execution_mode',
    ...Array.from(form.elements)
      .filter((element) => element.name)
      .map((element) => element.name),
  ]);
  const datasetInfo = {
    agnews: {
      note: '120 000 artículos · 4 clases · softmax con rasgos hash',
      warning: 'AG News: hashing estable de unigramas y bigramas en 2 048 dimensiones.',
    },
    bank: {
      note: '41 188 filas · clasificación binaria · logística',
      warning: 'Bank Marketing: quitar la columna duration para evitar fuga de información.',
    },
    diabetes: {
      note: '253 680 filas · 3 clases desbalanceadas · softmax',
      warning: 'Diabetes CDC: usar la etiqueta Diabetes_012 (0, 1, 2).',
    },
    adult: {
      note: 'Datos existentes · prueba de regresión del CenFL',
      warning: 'Adult se conserva como referencia de regresión; el diseño añade tres datasets nuevos.',
    },
  };
  const defaults = {
    execution_mode: 'simulation',
    n_clients: 10,
    rounds: 50,
    n_seeds: 3,
    min_clients: 2,
    run_name: 'experimento_semifed',
    dataset: 'bank',
    seed: 42,
    scheme: 'noniid',
    alpha: 0.5,
    val_frac: 0.1,
    test_frac: 0.2,
    min_js: 0,
    min_partition_size: 200,
    local_epochs: 1,
    batch_size: 64,
    lr: 0.1,
    l2: 0.0001,
    hash_dim: 2048,
    method: 'fedavg',
    mu: 0.01,
    server_momentum: 0.9,
    server_lr: 1,
    momentum_handoff: 'transfer',
    policy: 'rr',
    policy_seed: 42,
    bandit_c: 1,
    bandit_window: 30,
    reward_l1: 0,
    reward_l2: 0.6,
    reward_l3: 0.2,
    reward_l4: 1,
    round_timeout: 30,
    connect_timeout: 120,
    round_retries: 1,
    retry_interval: 3,
    reconnect_interval: 4,
    handoff_timeout: 10,
    round_delay: 0,
    listen_port: 8080,
    advertise: '',
    sim_bw_min: 1,
    sim_bw_max: 100,
    sim_drop_max: 0.2,
  };

  function setField(name, value) {
    const controls = form.elements[name];
    if (!controls) return;
    if (controls instanceof RadioNodeList) {
      Array.from(controls).forEach((control) => {
        control.checked = control.value === String(value);
      });
    } else {
      controls.value = String(value);
    }
  }

  function validateConfigObject(config, requireVersion) {
    if (!config || typeof config !== 'object' || Array.isArray(config)) {
      throw new Error('El archivo debe contener un objeto JSON.');
    }
    if (requireVersion && config.schema_version !== 1) {
      throw new Error('Versión de esquema no compatible; se esperaba schema_version: 1.');
    }
    const unknownFields = Object.keys(config).filter((key) => key !== 'schema_version' && !importedFields.has(key));
    if (unknownFields.length > 0) {
      throw new Error(`Campos no reconocidos: ${unknownFields.join(', ')}.`);
    }

    for (const [name, value] of Object.entries(config)) {
      if (name === 'schema_version') continue;
      if (numberFields.has(name)) {
        if (typeof value !== 'number' || !Number.isFinite(value)) {
          throw new Error(`El campo ${name} debe ser un número finito.`);
        }
      } else if (typeof value !== 'string') {
        throw new Error(`El campo ${name} debe ser texto.`);
      }

      const control = form.elements[name];
      let choices = [];
      if (control instanceof RadioNodeList) {
        choices = Array.from(control, (item) => item.value);
      } else if (control instanceof HTMLSelectElement) {
        choices = Array.from(control.options, (option) => option.value);
      }
      if (choices.length > 0 && !choices.includes(String(value))) {
        throw new Error(`Valor no reconocido para ${name}: ${value}.`);
      }
    }
  }

  function loadFields(values) {
    for (const [name, value] of Object.entries(values)) {
      if (importedFields.has(name)) setField(name, value);
    }
  }

  function selectedValue(name) {
    const control = form.elements[name];
    if (!control) return '';
    return control instanceof RadioNodeList ? control.value : control.value;
  }

  function readConfig() {
    const config = {};
    for (const name of importedFields) {
      if (name === 'execution_mode') {
        config[name] = selectedValue(name);
      } else {
        const value = selectedValue(name);
        config[name] = numberFields.has(name) ? Number(value) : value.trim();
      }
    }
    return config;
  }

  function setActionMessage(message, isError = false) {
    actionMessage.textContent = message;
    actionMessage.classList.toggle('is-error', isError);
  }

  function updateConditionalFields(config) {
    document.getElementById('alpha-field').classList.toggle('is-disabled', config.scheme === 'iid');
    form.elements.alpha.disabled = config.scheme === 'iid';
    form.elements.min_js.disabled = config.scheme === 'iid';
    document.getElementById('fedprox-fields').hidden = config.method !== 'fedprox';
    document.getElementById('fedavgm-fields').hidden = config.method !== 'fedavgm';
    document.getElementById('bandit-fields').hidden = config.policy !== 'bandit';
    document.querySelectorAll('.simulation-only').forEach((element) => {
      element.hidden = config.execution_mode !== 'simulation';
    });
    document.querySelectorAll('.field-agnews-only').forEach((element) => {
      element.hidden = config.dataset !== 'agnews';
    });

    const details = datasetInfo[config.dataset];
    document.getElementById('dataset-note').textContent = details.note;
    document.getElementById('dataset-callout').textContent = details.warning;
  }

  function setCrossFieldErrors(config) {
    const errors = [];
    form.elements.min_clients.setCustomValidity('');
    form.elements.val_frac.setCustomValidity('');
    form.elements.sim_bw_max.setCustomValidity('');

    if (config.min_clients > config.n_clients) {
      form.elements.min_clients.setCustomValidity('No puede superar el número de peers.');
      errors.push('Los clientes mínimos no pueden superar el número de peers.');
    }
    if (config.val_frac + config.test_frac >= 0.9) {
      form.elements.val_frac.setCustomValidity('La suma de validación y prueba debe ser menor que 0.9.');
      errors.push('Validación y prueba deben sumar menos de 0.9.');
    }
    if (config.execution_mode === 'simulation' && config.sim_bw_max < config.sim_bw_min) {
      form.elements.sim_bw_max.setCustomValidity('Debe ser mayor o igual al ancho de banda mínimo.');
      errors.push('El ancho de banda máximo debe ser mayor o igual al mínimo.');
    }
    return errors;
  }

  function findInvalidControls() {
    return Array.from(form.elements).filter((control) => {
      if (!control.name || control.disabled || control.type === 'radio') return false;
      if (control.closest('[hidden]')) return false;
      return !control.validity.valid;
    });
  }

  function configForExport(config) {
    return {
      schema_version: 1,
      execution_mode: config.execution_mode,
      dataset: config.dataset,
      method: config.method,
      policy: config.policy,
      n_clients: config.n_clients,
      rounds: config.rounds,
      n_seeds: config.n_seeds,
      min_clients: config.min_clients,
      run_name: config.run_name,
      local_epochs: config.local_epochs,
      batch_size: config.batch_size,
      lr: config.lr,
      l2: config.l2,
      seed: config.seed,
      policy_seed: config.policy_seed,
      val_frac: config.val_frac,
      test_frac: config.test_frac,
      scheme: config.scheme,
      alpha: config.alpha,
      min_partition_size: config.min_partition_size,
      min_js: config.min_js,
      mu: config.mu,
      server_momentum: config.server_momentum,
      server_lr: config.server_lr,
      momentum_handoff: config.momentum_handoff,
      bandit_c: config.bandit_c,
      bandit_window: config.bandit_window,
      reward_l1: config.reward_l1,
      reward_l2: config.reward_l2,
      reward_l3: config.reward_l3,
      reward_l4: config.reward_l4,
      round_timeout: config.round_timeout,
      connect_timeout: config.connect_timeout,
      round_retries: config.round_retries,
      retry_interval: config.retry_interval,
      reconnect_interval: config.reconnect_interval,
      handoff_timeout: config.handoff_timeout,
      round_delay: config.round_delay,
      listen_port: config.listen_port,
      advertise: config.advertise,
      hash_dim: config.hash_dim,
      sim_bw_min: config.sim_bw_min,
      sim_bw_max: config.sim_bw_max,
      sim_drop_max: config.sim_drop_max,
    };
  }

  function updatePreview() {
    const config = readConfig();
    updateConditionalFields(config);
    const crossErrors = setCrossFieldErrors(config);
    const invalidControls = findInvalidControls();
    const isValid = crossErrors.length === 0 && invalidControls.length === 0;
    const exported = configForExport(config);

    preview.textContent = JSON.stringify(exported, null, 2);
    downloadButton.disabled = !isValid;
    copyButton.disabled = !isValid;
    validationIndicator.classList.toggle('is-valid', isValid);
    validationIndicator.classList.toggle('is-invalid', !isValid);
    validationIndicator.lastChild.textContent = isValid ? ' Válida' : ' Revisar';
    validationMessage.classList.toggle('is-error', !isValid);

    if (isValid) {
      validationMessage.textContent = 'Parámetros dentro de los rangos definidos en el diseño.';
    } else if (crossErrors.length > 0) {
      validationMessage.textContent = crossErrors[0];
    } else {
      validationMessage.textContent = `Revisa ${invalidControls[0].name}: el valor está fuera del rango permitido.`;
    }

    const modeNames = { simulation: 'Simulación local', physical: '5 PCs físicas' };
    const datasetNames = {
      agnews: 'AG News',
      bank: 'Bank Marketing',
      diabetes: 'Diabetes CDC',
      adult: 'Adult',
    };
    const methodNames = { fedavg: 'FedAvg', fedprox: 'FedProx', fedavgm: 'FedAvgM' };
    const policyNames = { rr: 'Round-Robin', lottery: 'Lotería', bandit: 'Bandit UCB', fixed: 'Fija' };
    document.getElementById('summary-peers').textContent = config.n_clients;
    document.getElementById('summary-rounds').textContent = config.rounds;
    document.getElementById('summary-mode').textContent = modeNames[config.execution_mode];
    document.getElementById('summary-run-name').textContent = config.run_name || 'Sin nombre';
    document.getElementById('summary-dataset').textContent = datasetNames[config.dataset];
    document.getElementById('summary-partition').textContent =
      config.scheme === 'iid' ? 'Distribución IID' : `Dirichlet · non-IID · α ${config.alpha}`;
    document.getElementById('summary-method').textContent = methodNames[config.method];
    document.getElementById('summary-policy').textContent = `Agregador: ${policyNames[config.policy]}`;
    document.getElementById('summary-training').textContent =
      `${config.local_epochs} ${config.local_epochs === 1 ? 'época' : 'épocas'} · batch ${config.batch_size}`;
    document.getElementById('summary-optimizer').textContent = `lr ${config.lr} · L2 ${config.l2}`;
    document.getElementById('summary-seeds').textContent =
      `${config.n_seeds} ${config.n_seeds === 1 ? 'semilla' : 'semillas'}`;
    document.getElementById('summary-seed').textContent = `Semilla base: ${config.seed}`;

    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(config));
    } catch (error) {
      setActionMessage(`No se pudo guardar el borrador local: ${error.message}`, true);
    }
  }

  function persistAndRender() {
    setActionMessage('');
    updatePreview();
    updateDropControls();
  }

  function loadSavedConfig() {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved === null) {
        loadFields(defaults);
        return;
      }
      const parsed = JSON.parse(saved);
      validateConfigObject(parsed, false);
      loadFields({ ...defaults, ...parsed });
    } catch (error) {
      loadFields(defaults);
      setActionMessage(`No se pudo leer el borrador guardado; se cargaron los valores iniciales. ${error.message}`, true);
    }
  }

  function saveFile() {
    if (!updatePreviewAndCheck()) return;
    const config = configForExport(readConfig());
    const blob = new Blob([`${JSON.stringify(config, null, 2)}\n`], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const filename = config.run_name.replace(/[^a-z0-9_-]+/gi, '_') || 'sfl_config';
    const link = document.createElement('a');
    link.href = url;
    link.download = `sfl_${filename}.json`;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    setActionMessage(`Configuración exportada como sfl_${filename}.json.`);
  }

  function updatePreviewAndCheck() {
    updatePreview();
    return !downloadButton.disabled;
  }

  async function copyConfig() {
    if (!updatePreviewAndCheck()) return;
    try {
      await navigator.clipboard.writeText(preview.textContent);
      setActionMessage('JSON copiado al portapapeles.');
    } catch (error) {
      setActionMessage(`No se pudo acceder al portapapeles (${error.message}). Usa «Exportar JSON».`, true);
    }
  }

  async function importConfig(file) {
    try {
      const parsed = JSON.parse(await file.text());
      validateConfigObject(parsed, true);
      loadFields({ ...defaults, ...parsed });
      persistAndRender();
      setActionMessage('Configuración importada y guardada en este navegador.');
    } catch (error) {
      setActionMessage(`No se pudo importar la configuración: ${error.message}`, true);
    } finally {
      importInput.value = '';
    }
  }

  function setRunMessage(message, type = '') {
    runMessage.textContent = message;
    runMessage.classList.toggle('is-error', type === 'error');
    runMessage.classList.toggle('is-success', type === 'success');
  }

  function updateDropControls() {
    const config = readConfig();
    const workerSelect = document.getElementById('drop-worker');
    const previousWorker = workerSelect.value;
    const count = Number.isInteger(config.n_clients) && config.n_clients > 0 ? config.n_clients : 1;
    workerSelect.replaceChildren();
    for (let index = 1; index <= count; index += 1) {
      const option = document.createElement('option');
      option.value = `WORKER_${index}`;
      option.textContent = `WORKER_${index}`;
      workerSelect.append(option);
    }
    if (previousWorker && Array.from(workerSelect.options).some((option) => option.value === previousWorker)) {
      workerSelect.value = previousWorker;
    }
    const rounds = Number.isInteger(config.rounds) && config.rounds > 0 ? config.rounds : 1;
    const roundInput = document.getElementById('drop-round');
    roundInput.max = String(rounds);
    if (Number(roundInput.value) > rounds) roundInput.value = String(rounds);
    const disabled = !dropToggle.checked;
    workerSelect.disabled = disabled;
    roundInput.disabled = disabled;
    document.getElementById('drop-seconds').disabled = disabled;
  }

  function prepareCenflPreset() {
    loadFields({
      execution_mode: 'simulation',
      dataset: 'adult',
      method: 'fedavg',
      policy: 'fixed',
      n_clients: 4,
      rounds: 10,
      min_clients: 2,
      scheme: 'iid',
      min_js: 0,
      min_partition_size: 200,
    });
    persistAndRender();
    setRunMessage('Preset listo: Adult, FedAvg, coordinador fijo, 4 peers y 10 rondas.', 'success');
  }

  function configForLocalRun(config) {
    const unsupported = [];
    if (config.execution_mode !== 'simulation') unsupported.push('simulación local');
    if (config.dataset !== 'adult') unsupported.push('dataset Adult');
    if (config.method !== 'fedavg') unsupported.push('FedAvg');
    if (config.policy !== 'fixed') unsupported.push('coordinador fijo');
    if (unsupported.length > 0) {
      throw new Error(`El CenFL actual requiere ${unsupported.join(', ')}. Usa «Cargar preset CenFL» o cambia esos campos.`);
    }
    const fields = [
      'n_clients',
      'rounds',
      'min_clients',
      'local_epochs',
      'batch_size',
      'lr',
      'l2',
      'seed',
      'val_frac',
      'test_frac',
      'scheme',
      'alpha',
      'min_partition_size',
      'min_js',
      'round_timeout',
      'connect_timeout',
      'round_retries',
      'retry_interval',
      'reconnect_interval',
      'round_delay',
    ];
    const result = {};
    for (const name of fields) result[name] = config[name];
    return result;
  }

  async function startLocalRun() {
    if (!backendAvailable) {
      setRunMessage('Inicia el servidor local con «python -m dashboard.server».', 'error');
      return;
    }
    if (liveRunStatus === 'running') {
      setRunMessage('Ya hay una ejecución en curso.', 'error');
      return;
    }
    try {
      if (!updatePreviewAndCheck()) {
        throw new Error(validationMessage.textContent);
      }
      const config = readConfig();
      const request = { config: configForLocalRun(config) };
      request.config.dataset = config.dataset;
      request.config.method = config.method;
      request.config.policy = config.policy;
      request.config.execution_mode = config.execution_mode;
      if (dropToggle.checked) {
        request.drop = {
          worker: document.getElementById('drop-worker').value,
          round: Number(document.getElementById('drop-round').value),
          seconds: Number(document.getElementById('drop-seconds').value),
        };
        if (!Number.isInteger(request.drop.round) || !Number.isFinite(request.drop.seconds)) {
          throw new Error('Configura una ronda y una duración válidas para la desconexión.');
        }
      }
      const response = await fetch('/api/runs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || `El servidor respondió ${response.status}.`);
      const reconnectNote = request.drop
        ? ` Pausa efectiva entre rondas: ${Number(result.round_delay_effective).toFixed(2)} s para observar la reconexión.`
        : '';
      setRunMessage(`Ejecución ${result.run_id} iniciada. Las gráficas se actualizarán automáticamente.${reconnectNote}`, 'success');
      renderRunStatus('running');
    } catch (error) {
      setRunMessage(error.message, 'error');
    }
  }

  function setBackendState(available) {
    backendAvailable = available;
    backendIndicator.classList.toggle('is-online', available);
    backendIndicator.classList.toggle('is-offline', !available);
    backendLabel.textContent = available ? 'Backend local conectado' : 'Backend local desconectado';
    startRunButton.disabled = !available || liveRunStatus === 'running';
  }

  function renderRunStatus(status) {
    liveRunStatus = status;
    const labels = {
      idle: 'Sin ejecución',
      running: 'En curso',
      completed: 'Completada',
      aborted: 'Abortada',
      failed: 'Error',
    };
    runStatusBadge.textContent = labels[status] || status;
    runStatusBadge.classList.toggle('is-running', status === 'running');
    runStatusBadge.classList.toggle('is-completed', status === 'completed');
    runStatusBadge.classList.toggle('is-failed', status === 'failed' || status === 'aborted');
    startRunButton.disabled = !backendAvailable || status === 'running';
    startRunButton.textContent = status === 'running' ? 'Ejecución en curso…' : 'Iniciar ejecución';
  }

  function percent(value) {
    return Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '—';
  }

  function formatMetric(value) {
    return Number.isFinite(value) ? value.toFixed(3) : '—';
  }

  function appendSvg(parent, tag, attributes = {}, text = '') {
    const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, String(value));
    if (text) element.textContent = text;
    parent.append(element);
    return element;
  }

  function drawChart(container, series, options = {}) {
    container.replaceChildren();
    const available = series.flatMap((item) => item.values.filter((point) => Number.isFinite(point.value)));
    if (available.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'chart-empty';
      empty.textContent = 'El gráfico se llenará al cerrar la primera ronda.';
      container.append(empty);
      return;
    }

    const width = Math.max(container.clientWidth, 240);
    const height = 130;
    const margin = { top: 8, right: 8, bottom: 23, left: 36 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const values = available.map((point) => point.value);
    const minimum = options.minimum ?? Math.min(...values);
    let maximum = options.maximum ?? Math.max(...values);
    if (maximum <= minimum) maximum = minimum + 1;
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', options.label || 'Gráfico de métricas por ronda');

    const formatAxis = options.formatAxis || ((value) => value.toFixed(2));
    for (let tick = 0; tick <= 4; tick += 1) {
      const y = margin.top + (plotHeight * tick) / 4;
      const value = maximum - ((maximum - minimum) * tick) / 4;
      appendSvg(svg, 'line', { x1: margin.left, y1: y, x2: width - margin.right, y2: y, class: 'chart-grid-line' });
      appendSvg(svg, 'text', { x: margin.left - 5, y: y + 3, 'text-anchor': 'end', class: 'chart-axis-label' }, formatAxis(value));
    }

    const pointCount = Math.max(...series.map((item) => item.values.length));
    const xFor = (index) => margin.left + (pointCount <= 1 ? 0 : (plotWidth * index) / (pointCount - 1));
    const yFor = (value) => margin.top + ((maximum - value) / (maximum - minimum)) * plotHeight;
    const rounds = series[0].values.map((point) => point.round);
    const firstRound = rounds[0];
    const lastRound = rounds[rounds.length - 1];
    const middleIndex = Math.floor((pointCount - 1) / 2);
    const middleRound = rounds[middleIndex];
    for (const [index, round] of [[0, firstRound], [middleIndex, middleRound], [pointCount - 1, lastRound]]) {
      if (round === undefined) continue;
      appendSvg(svg, 'text', {
        x: xFor(index),
        y: height - 5,
        'text-anchor': index === 0 ? 'start' : index === pointCount - 1 ? 'end' : 'middle',
        class: 'chart-axis-label',
      }, `R${round}`);
    }

    series.forEach((item) => {
      const points = item.values
        .map((point, index) => Number.isFinite(point.value) ? `${xFor(index)},${yFor(point.value)}` : null)
        .filter(Boolean);
      if (points.length > 1) {
        appendSvg(svg, 'polyline', {
          points: points.join(' '),
          fill: 'none',
          stroke: item.color,
          'stroke-width': 2,
          'stroke-linecap': 'round',
          'stroke-linejoin': 'round',
        });
      }
      const last = item.values[item.values.length - 1];
      if (last && Number.isFinite(last.value)) {
        appendSvg(svg, 'circle', {
          cx: xFor(item.values.length - 1),
          cy: yFor(last.value),
          r: 3,
          fill: item.color,
        });
      }
    });
    container.append(svg);

    const legend = document.createElement('div');
    legend.className = 'chart-legend';
    series.forEach((item) => {
      const entry = document.createElement('span');
      const swatch = document.createElement('i');
      swatch.style.backgroundColor = item.color;
      entry.append(swatch, document.createTextNode(item.name));
      legend.append(entry);
    });
    container.append(legend);
  }

  function renderCharts(metrics, clientsTotal) {
    const rows = metrics.slice(-50);
    const points = (field) => rows
      .map((row) => ({ round: row.round, value: row[field] }))
      .filter((point) => Number.isFinite(point.round));
    drawChart(document.getElementById('chart-quality'), [
      { name: 'Accuracy', color: 'var(--accent)', values: points('test_accuracy') },
      { name: 'F1 macro', color: 'var(--violet)', values: points('test_f1_macro') },
    ], { minimum: 0, maximum: 1, formatAxis: (value) => `${Math.round(value * 100)}%`, label: 'Accuracy y F1 macro por ronda' });
    const lossValues = points('test_loss');
    const lossMax = Math.max(0.1, ...lossValues.map((point) => point.value).filter(Number.isFinite)) * 1.1;
    drawChart(document.getElementById('chart-loss'), [
      { name: 'Loss', color: 'var(--coral)', values: lossValues },
    ], { minimum: 0, maximum: lossMax, formatAxis: (value) => value.toFixed(2), label: 'Pérdida de prueba por ronda' });
    drawChart(document.getElementById('chart-participation'), [
      { name: 'Esperados', color: 'var(--muted)', values: points('expected') },
      { name: 'Respondieron', color: 'var(--violet)', values: points('responded') },
    ], {
      minimum: 0,
      maximum: Math.max(clientsTotal, 1),
      formatAxis: (value) => String(Math.round(value)),
      label: 'Peers esperados y participantes por ronda',
    });
  }

  const connectionLabels = {
    awaiting: ['Esperando', ''],
    connected: ['Conectado', 'is-connected'],
    ready: ['Listo', 'is-ready'],
    reconnected: ['Reconectado', 'is-connected'],
    disconnected: ['Desconectado', 'is-disconnected'],
  };
  const roundStatusLabels = {
    ok: 'participó',
    timeout: 'timeout',
    disconnected: 'desconectado',
    absent: 'ausente',
    send_failed: 'envío fallido',
  };

  function renderClients(clients) {
    const container = document.getElementById('live-clients');
    container.replaceChildren();
    document.getElementById('client-count-label').textContent = `${clients.length} ${clients.length === 1 ? 'peer' : 'peers'}`;
    if (clients.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'empty-state';
      empty.textContent = 'Los estados aparecerán al iniciar una ejecución.';
      container.append(empty);
      return;
    }
    clients.forEach((client) => {
      const row = document.createElement('div');
      row.className = 'client-row';
      const id = document.createElement('span');
      id.className = 'client-id';
      id.textContent = client.id;
      const status = document.createElement('span');
      const [label, className] = connectionLabels[client.connection] || connectionLabels.awaiting;
      status.className = `client-status ${className}`;
      const roundStatus = roundStatusLabels[client.last_round_status];
      status.textContent = roundStatus ? `${label} · ${roundStatus}` : label;
      status.title = client.last_round == null ? label : `${label}; última participación: ronda ${client.last_round}`;
      row.append(id, status);
      container.append(row);
    });
  }

  const eventLabels = {
    experiment_start: 'Experimento iniciado',
    round_start: 'Ronda iniciada',
    round_aggregated: 'Ronda agregada',
    round_failed: 'Ronda fallida',
    client_timeout: 'Timeout del peer',
    disconnected: 'Peer desconectado',
    reconnected: 'Peer reconectado',
    participation_recovered: 'Participación recuperada',
    connected: 'Conexión segura',
    registered: 'Peer registrado',
    partition_confirmed: 'Partición confirmada',
    synced: 'Peer sincronizado',
    experiment_end: 'Experimento finalizado',
    experiment_aborted: 'Experimento abortado',
  };

  function renderEvents(events) {
    const container = document.getElementById('live-events');
    container.replaceChildren();
    const recent = events.slice(-24).reverse();
    document.getElementById('event-count-label').textContent = `${events.length} ${events.length === 1 ? 'evento' : 'eventos'}`;
    if (recent.length === 0) {
      const empty = document.createElement('li');
      empty.className = 'empty-state';
      empty.textContent = 'Las rondas, desconexiones y reconexiones aparecerán aquí.';
      container.append(empty);
      return;
    }
    recent.forEach((event) => {
      const item = document.createElement('li');
      item.className = 'live-event';
      const time = document.createElement('time');
      time.textContent = event.elapsed_s == null ? event.ts || '' : `+${event.elapsed_s}s`;
      const body = document.createElement('span');
      body.className = 'live-event-body';
      const title = document.createElement('span');
      title.className = 'live-event-title';
      const round = event.round ? ` · R${event.round}` : '';
      const client = event.client ? ` · ${event.client}` : '';
      title.textContent = `${eventLabels[event.event] || event.event || 'Evento'}${round}${client}`;
      body.append(title);
      if (event.detail) {
        const detail = document.createElement('span');
        detail.className = 'live-event-detail';
        detail.textContent = event.detail;
        body.append(detail);
      }
      item.append(time, body);
      container.append(item);
    });
  }

  function renderLiveState(data) {
    const run = data.run || {};
    renderRunStatus(run.status || 'idle');
    const metrics = data.metrics || [];
    const latest = metrics[metrics.length - 1] || {};
    const currentRound = run.current_round || 0;
    const total = run.rounds_total || 0;
    document.getElementById('live-round').textContent = total ? `${currentRound}/${total}` : '—';
    document.getElementById('live-progress').textContent =
      run.status === 'running'
        ? `${run.rounds_completed || 0} rondas agregadas · ${run.rounds_attempted || 0} intentos`
        : run.status === 'idle'
          ? 'Esperando ejecución'
          : `${run.rounds_completed || 0} rondas agregadas`;
    document.getElementById('live-accuracy').textContent = percent(latest.test_accuracy);
    document.getElementById('live-f1').textContent = percent(latest.test_f1_macro);
    document.getElementById('live-connected').textContent = run.id ? `${run.active_clients || 0}/${run.clients_total || 0}` : '—';
    document.getElementById('live-client-summary').textContent = run.id ? 'Conexiones actuales' : 'Sin peers registrados';
    renderCharts(metrics, run.clients_total || 0);
    renderClients(data.clients || []);
    renderEvents(data.events || []);
    document.getElementById('live-data-error').textContent = data.data_error || '';
    if (run.error) setRunMessage(run.error, 'error');
    else if (run.status === 'completed') setRunMessage(`Ejecución ${run.id} finalizada. Resultados guardados en phase2_hardware_semifl\\results\\${run.id}.`, 'success');
    else if (run.status === 'aborted') setRunMessage(`Ejecución abortada: ${run.summary?.aborted || 'se agotaron los reintentos.'}`, 'error');
  }

  let pollScheduled = false;
  async function pollLiveState() {
    if (pollScheduled) return;
    pollScheduled = true;
    try {
      const response = await fetch('/api/status', { cache: 'no-store' });
      if (!response.ok) throw new Error(`El servidor respondió ${response.status}.`);
      const state = await response.json();
      setBackendState(true);
      renderLiveState(state);
    } catch (error) {
      setBackendState(false);
      document.getElementById('live-data-error').textContent = '';
      if (liveRunStatus === 'idle') {
        setRunMessage('Para activar el monitoreo, ejecuta «python -m dashboard.server» desde phase2_hardware_semifl.');
      }
    } finally {
      pollScheduled = false;
      window.setTimeout(pollLiveState, 1200);
    }
  }

  form.addEventListener('input', persistAndRender);
  form.addEventListener('change', (event) => {
    if (event.target.name === 'execution_mode') {
      const presets = event.target.value === 'physical'
        ? { n_clients: 5, rounds: 30 }
        : { n_clients: 10, rounds: 50 };
      setField('n_clients', presets.n_clients);
      setField('rounds', presets.rounds);
    }
    persistAndRender();
  });

  document.getElementById('reset-button').addEventListener('click', () => {
    loadFields(defaults);
    persistAndRender();
    setActionMessage('Configuración restablecida a los valores recomendados.');
  });
  downloadButton.addEventListener('click', saveFile);
  copyButton.addEventListener('click', copyConfig);
  document.getElementById('import-button').addEventListener('click', () => importInput.click());
  document.getElementById('prepare-cenfl-button').addEventListener('click', prepareCenflPreset);
  startRunButton.addEventListener('click', startLocalRun);
  dropToggle.addEventListener('change', updateDropControls);
  importInput.addEventListener('change', (event) => {
    const [file] = event.target.files;
    if (file) importConfig(file);
  });

  loadSavedConfig();
  updatePreview();
  updateDropControls();
  pollLiveState();
})();
