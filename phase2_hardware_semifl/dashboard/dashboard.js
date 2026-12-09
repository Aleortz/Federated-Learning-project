'use strict';

(() => {
  const STORAGE_KEY = 'sfl.semidescentralized.dashboard.v2';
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
  let runMode = 'semi';
  const LR_RECOMENDADO = { adult: 0.1, bank: 0.1, diabetes: 0.1, agnews: 1.0 };
  const PEER_COLORS = ['#bd1e7a', '#74428a', '#f15d42', '#2f7d8c', '#c98a1b', '#4f6bd8',
    '#35704d', '#9b4dca', '#d4577f', '#5a6b7d', '#a3361f', '#1e9bbd'];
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
    'bandit_c',
    'bandit_gamma',
    'reward_beta',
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
  ]);
  const importedFields = new Set([
    'execution_mode',
    ...Array.from(form.elements)
      .filter((element) => element.name)
      .map((element) => element.name),
  ]);
  const datasetInfo = {
    agnews: {
      note: '30 000 de 120 000 noticias · 4 clases · softmax con rasgos hash',
      warning: 'AG News: hashing crc32 de unigramas y bigramas; usa lr 1.0 y un ancho de banda ×30 (mensajes de ~44 KB).',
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
    fixed_aggregator: '',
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
    policy: 'bandit',
    bandit_c: 0.05,
    bandit_gamma: 0.95,
    reward_beta: 0.1,
    round_timeout: 10,
    connect_timeout: 120,
    round_retries: 1,
    retry_interval: 3,
    reconnect_interval: 4,
    handoff_timeout: 10,
    round_delay: 0,
    listen_port: 8080,
    advertise: '',
    sim_bw_min: 0.1,
    sim_bw_max: 10,
  };

  const DATASET_NAMES = { agnews: 'AG News', bank: 'Bank Marketing', diabetes: 'Diabetes CDC', adult: 'Adult' };
  const METHOD_NAMES = { fedavg: 'FedAvg', fedprox: 'FedProx', fedavgm: 'FedAvgM' };
  const POLICY_NAMES = { rr: 'Round-Robin', lottery: 'Lotería', bandit: 'Agente D-UCB', fixed: 'Fija (CenFL)' };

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
    if (requireVersion && config.schema_version !== 2) {
      throw new Error('Versión de esquema no compatible; se esperaba schema_version: 2 (panel v2).');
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
    document.getElementById('fixed-fields').hidden = config.policy !== 'fixed';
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
      schema_version: 2,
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
      bandit_gamma: config.bandit_gamma,
      reward_beta: config.reward_beta,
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

    const modeNames = { simulation: 'Simulación local', physical: 'PCs físicas' };
    const datasetNames = DATASET_NAMES;
    const methodNames = METHOD_NAMES;
    const policyNames = POLICY_NAMES;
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
    updateRunPanel();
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
    setRunMode('cenfl');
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

  async function postJson(path, body) {
    const response = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `El servidor respondió ${response.status}.`);
    return result;
  }

  async function startCenflRun() {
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
    const result = await postJson('/api/runs', request);
    const reconnectNote = request.drop
      ? ` Pausa efectiva entre rondas: ${Number(result.round_delay_effective).toFixed(2)} s para observar la reconexión.`
      : '';
    setRunMessage(`Ejecución ${result.run_id} iniciada. Las gráficas se actualizarán automáticamente.${reconnectNote}`, 'success');
  }

  const SEMI_FIELDS = ['dataset', 'method', 'policy', 'scheme', 'alpha', 'n_clients', 'rounds', 'min_clients',
    'local_epochs', 'batch_size', 'lr', 'l2', 'seed', 'val_frac', 'test_frac', 'min_partition_size', 'min_js',
    'round_timeout', 'connect_timeout', 'round_retries', 'retry_interval', 'round_delay', 'mu', 'server_momentum',
    'server_lr', 'momentum_handoff', 'handoff_timeout', 'bandit_c', 'bandit_gamma', 'reward_beta', 'hash_dim',
    'fixed_aggregator'];

  function semiNetwork(config) {
    const degrade = document.getElementById('net-degrade-on').checked;
    const fail = document.getElementById('net-fail-on').checked;
    return {
      heterogeneo: document.getElementById('net-hetero').checked,
      bw_min: config.sim_bw_min,
      bw_max: config.sim_bw_max,
      degradar: degrade ? Number(document.getElementById('net-degrade-round').value) : null,
      fallo_agregador: fail ? Number(document.getElementById('net-fail-round').value) : null,
    };
  }

  async function startSemiRun() {
    const config = readConfig();
    if (config.execution_mode !== 'simulation') {
      throw new Error('El modo «5 PCs físicas» se ejecuta por consola: usa la pestaña «Demo física» para observarlo.');
    }
    if (config.n_clients > 12) throw new Error('La simulación en una PC admite hasta 12 peers.');
    const payload = {};
    for (const name of SEMI_FIELDS) payload[name] = config[name];
    const network = semiNetwork(config);
    if (network.degradar !== null && !network.heterogeneo) {
      throw new Error('Para degradar un peer activa la red heterogénea.');
    }
    if (network.fallo_agregador !== null && config.round_retries < 1) {
      throw new Error('Para simular la caída del agregador sube «Reintentos» (sección 06) a 1 o más.');
    }
    const result = await postJson('/api/runs', { architecture: 'semi', config: payload, network });
    setRunMessage(`Ejecución ${result.run_id} iniciada: cargando datos, repartiendo particiones y abriendo la malla segura…`, 'success');
  }

  const ORQ_FIELDS = ['n_clients', 'rounds', 'min_clients', 'local_epochs', 'batch_size', 'lr', 'l2', 'seed', 'scheme',
    'alpha', 'min_js', 'min_partition_size', 'round_timeout', 'connect_timeout', 'round_retries', 'retry_interval',
    'round_delay', 'dataset', 'method', 'policy', 'mu', 'server_momentum', 'server_lr', 'momentum_handoff',
    'handoff_timeout', 'bandit_c', 'bandit_gamma', 'reward_beta', 'hash_dim', 'fixed_aggregator'];
  let lastProcesses = [];
  let envIp = '';

  function watchRole() {
    return form.ownerDocument.querySelector('input[name="watch-role"]:checked')?.value || 'orq';
  }

  function runningProcess(name) {
    return lastProcesses.find((proc) => proc.name === name && proc.running);
  }

  async function startWatch() {
    const role = watchRole();
    const name = document.getElementById('watch-run').value.trim();
    const ip = document.getElementById('watch-ip').value.trim();
    const myId = document.getElementById('watch-id').value.trim();
    const myIp = document.getElementById('watch-myip').value.trim();
    const backupIp = document.getElementById('watch-backup-ip').value.trim();
    const conPuerto = (host, puerto) => (/:\d+$/.test(host) ? host : `${host}:${puerto}`);
    if (role === 'observe') {
      if (!name) throw new Error('Escribe el run-name de la ejecución a observar.');
      const result = await postJson('/api/watch', { run: name });
      setRunMessage(`Observando results\\${result.run_id}.`, 'success');
      renderRunStatus('watching');
      return;
    }
    const config = readConfig();
    if (role === 'peer') {
      const own = myId && runningProcess(`peer_${myId}`);
      if (own) {
        await postJson('/api/process/stop', { name: `peer_${myId}` });
        setRunMessage(`Peer ${myId} desconectado.`, 'success');
        return;
      }
      if (!myId) throw new Error('Escribe tu ID (el de tu clave en keys/).');
      if (!ip) throw new Error('Escribe la IP del orquestador (la de Bryan).');
      const peer = { id: myId, master: ip };     // el dataset y la semilla los manda el orquestador
      if (myIp) peer.advertise = myIp;
      if (backupIp) peer.respaldo = conPuerto(backupIp, 8082);
      await postJson('/api/process/start', { kind: 'peer', peer });
      setRunMessage(`Peer ${myId} lanzado: se conecta a ${ip}:8080${backupIp ? ` (respaldo ${conPuerto(backupIp, 8082)})` : ''}`
        + ' y espera el plan de cada ronda. Mira su log abajo.', 'success');
      return;
    }
    const orq = runningProcess('orquestador');
    if (orq) {
      await postJson('/api/process/stop', { name: 'orquestador' });
      if (orq.meta?.backup || backupIp) {
        // con respaldo: detener = CAIDA del orquestador; el peer de esta PC sigue y se pasa al respaldo
        setRunMessage(role === 'backup' ? 'Respaldo detenido.'
          : 'Orquestador detenido (caída): el respaldo toma el control en ~10 s. Tu peer sigue activo.', 'success');
        return;
      }
      for (const proc of lastProcesses.filter((p) => p.kind === 'peer' && p.running)) {
        await postJson('/api/process/stop', { name: proc.name });
      }
      await postJson('/api/watch/stop', {});
      setRunMessage('Orquestador detenido.', 'success');
      return;
    }
    if (!name) throw new Error('Escribe un run-name para la ejecución.');
    const payload = {};
    for (const field of ORQ_FIELDS) payload[field] = config[field];
    const request = { kind: 'orquestador', config: payload, run_name: name };
    if (role === 'backup') {
      if (!ip) throw new Error('Escribe la IP del orquestador principal (la de Bryan).');
      request.respaldo_de = conPuerto(ip, 8080);
      if (document.getElementById('watch-own-peer').checked) {
        if (!myId) throw new Error('Escribe tu ID de peer o desmarca «Lanzar también mi peer».');
        if (!myIp) throw new Error('Escribe la IP de LAN de esta PC.');
        request.peer = { id: myId, master: ip, advertise: myIp, listen: 8080, respaldo: `${myIp}:8082` };
      }
      await postJson('/api/process/start', request);
      setRunMessage(`Respaldo MASTER2 en espera (puerto 8082): recibe el estado de ${conPuerto(ip, 8080)} tras cada ronda `
        + 'y toma el control si el principal cae. Usa la MISMA configuración que el principal.', 'success');
      return;
    }
    if (document.getElementById('watch-own-peer').checked) {
      if (!myId) throw new Error('Escribe tu ID de peer o desmarca «Lanzar también mi peer».');
      if (!ip) throw new Error('Escribe la IP de LAN de esta PC: los demás peers se conectan a ella.');
      request.peer = { id: myId, listen: 8081, advertise: ip };
      if (backupIp) request.peer.respaldo = conPuerto(backupIp, 8082);
    }
    await postJson('/api/process/start', request);
    setRunMessage(`Orquestador lanzado (${config.n_clients} peers, ${DATASET_NAMES[config.dataset]}, ${METHOD_NAMES[config.method]}, `
      + `${POLICY_NAMES[config.policy]}). Que cada compañero conecte su peer a ${ip || 'esta PC'}.`, 'success');
  }

  async function startLocalRun() {
    if (!backendAvailable) {
      setRunMessage('Inicia el servidor local con «python -m dashboard.server».', 'error');
      return;
    }
    try {
      if (runMode === 'watch') {
        await startWatch();
        return;
      }
      if (liveRunStatus === 'watching') {
        await postJson('/api/watch/stop', {});
        setRunMessage('Observación detenida.', 'success');
        return;
      }
      if (liveRunStatus === 'running') throw new Error('Ya hay una ejecución en curso.');
      if (!updatePreviewAndCheck()) throw new Error(validationMessage.textContent);
      if (runMode === 'semi') await startSemiRun();
      else await startCenflRun();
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
      watching: 'Observando',
    };
    runStatusBadge.textContent = labels[status] || status;
    runStatusBadge.classList.toggle('is-running', status === 'running' || status === 'watching');
    runStatusBadge.classList.toggle('is-completed', status === 'completed');
    runStatusBadge.classList.toggle('is-failed', status === 'failed' || status === 'aborted');
    startRunButton.disabled = !backendAvailable || status === 'running';
    const labelsByMode = { semi: 'Iniciar simulación', watch: 'Observar ejecución', cenfl: 'Iniciar CenFL' };
    if (runMode === 'watch') {
      const role = watchRole();
      const myId = document.getElementById('watch-id').value.trim();
      startRunButton.disabled = !backendAvailable;
      if (role === 'orq') {
        startRunButton.textContent = runningProcess('orquestador') ? 'Detener orquestador' : 'Lanzar orquestador';
      } else if (role === 'backup') {
        startRunButton.textContent = runningProcess('orquestador') ? 'Detener respaldo' : 'Lanzar respaldo';
      } else if (role === 'peer') {
        startRunButton.textContent = myId && runningProcess(`peer_${myId}`) ? 'Desconectar mi peer' : 'Conectar mi peer';
      } else {
        startRunButton.textContent = status === 'watching' ? 'Detener observación' : 'Observar ejecución';
      }
      return;
    }
    startRunButton.textContent = status === 'running'
      ? 'Ejecución en curso…'
      : status === 'watching' ? 'Detener observación' : labelsByMode[runMode];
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
    const longest = series.reduce((a, b) => (b.values.length > a.values.length ? b : a), series[0]);
    const rounds = longest.values.map((point) => point.round);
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
    const rows = metrics.slice(-60);
    const points = (field, scale = 1) => rows
      .map((row) => ({ round: row.round, value: Number.isFinite(row[field]) ? row[field] * scale : NaN }))
      .filter((point) => Number.isFinite(point.round));
    const quality = [
      { name: 'Accuracy', color: 'var(--accent)', values: points('test_accuracy') },
      { name: 'F1 macro', color: 'var(--violet)', values: points('test_f1_macro') },
    ];
    if (rows.some((row) => Number.isFinite(row.test_auc_macro))) {
      quality.push({ name: 'AUC', color: '#2f7d8c', values: points('test_auc_macro') });
    }
    drawChart(document.getElementById('chart-quality'), quality,
      { minimum: 0, maximum: 1, formatAxis: (value) => `${Math.round(value * 100)}%`, label: 'Calidad por ronda' });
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
    const durations = points('duration_s');
    const durMax = Math.max(0.1, ...durations.map((p) => p.value).filter(Number.isFinite)) * 1.1;
    drawChart(document.getElementById('chart-duration'), [
      { name: 'Duración (s)', color: 'var(--violet)', values: durations },
    ], { minimum: 0, maximum: durMax, formatAxis: (value) => value.toFixed(durMax < 1 ? 2 : 1), label: 'Duración de la ronda' });
    drawChart(document.getElementById('chart-reward'), [
      { name: 'Recompensa', color: 'var(--accent)', values: points('reward') },
    ], { minimum: -1, maximum: 0, formatAxis: (value) => value.toFixed(2), label: 'Recompensa por ronda' });
    const kb = 1 / 1000;
    const bytes = [
      { name: 'Updates', color: 'var(--violet)', values: points('bytes_update', kb) },
      { name: 'Global', color: 'var(--accent)', values: points('bytes_global', kb) },
    ];
    if (rows.some((row) => (row.bytes_handoff || 0) > 0)) {
      bytes.push({ name: 'Handoff', color: 'var(--coral)', values: points('bytes_handoff', kb) });
    }
    const allKb = bytes.flatMap((b) => b.values.map((p) => p.value)).filter(Number.isFinite);
    drawChart(document.getElementById('chart-bytes'), bytes,
      { minimum: 0, maximum: Math.max(1, ...allKb) * 1.1, formatAxis: (value) => value.toFixed(1), label: 'KB por ronda' });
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
    aggregator_selected: 'Agregador elegido',
    aggregator_failed: 'El agregador no reportó',
    round_retry: 'Reintento de ronda',
    probe_done: 'Conectividad verificada',
    peer_unreachable: 'Peer no alcanzable',
    partition_sent: 'Partición enviada',
    late_join: 'Peer tardío',
    register_rejected: 'Registro rechazado',
    send_failed: 'Envío fallido',
    unexpected_message: 'Mensaje inesperado',
    partial_start: 'Inicio parcial',
    probe_timeout: 'Probe sin respuesta',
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

  // ------------------------------------------------------------------ semidescentralizado
  function peerColorMap(ids) {
    const map = {};
    [...ids].sort().forEach((id, index) => { map[id] = PEER_COLORS[index % PEER_COLORS.length]; });
    return map;
  }

  function shortId(id) {
    if (!id) return '—';
    const match = /^PEER_(\d+)$/.exec(id);
    return match ? `P${match[1]}` : id.slice(0, 6);
  }

  function formatKb(bytes) {
    if (!Number.isFinite(bytes)) return '—';
    return bytes >= 1e6 ? `${(bytes / 1e6).toFixed(2)} MB` : `${(bytes / 1e3).toFixed(1)} KB`;
  }

  function renderTopology(data, colors) {
    const container = document.getElementById('topology');
    container.replaceChildren();
    const run = data.run || {};
    const peers = data.clients || [];
    if (run.architecture !== 'semi' || peers.length === 0) {
      document.getElementById('topology-caption').textContent =
        'Orquestador (control) y peers (datos); el agregador cambia cada ronda';
      const empty = document.createElement('p');
      empty.className = 'chart-empty';
      empty.textContent = run.architecture === 'cenfl'
        ? 'El CenFL original tiene un coordinador fijo: no hay agregador rotativo.'
        : 'La topología aparecerá cuando los peers se registren.';
      container.append(empty);
      return;
    }
    const metrics = data.metrics || [];
    const last = metrics[metrics.length - 1] || {};
    const aggregator = run.current_aggregator || last.aggregator;
    const width = Math.max(container.clientWidth, 300);
    const height = 272;
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', `Topología: agregador ${aggregator || 'sin elegir'}`);
    const defs = appendSvg(svg, 'defs');
    for (const [id, color] of [['arrow-update', 'var(--accent)'], ['arrow-handoff', 'var(--coral)']]) {
      const marker = appendSvg(defs, 'marker', { id, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' });
      appendSvg(marker, 'path', { d: 'M 0 0 L 10 5 L 0 10 z', fill: color });
    }
    const orch = { x: width / 2, y: 30 };
    const cx = width / 2;
    const cy = 104;
    const rx = Math.min(width / 2 - 48, 250);
    const ry = 104;
    const pos = {};
    peers.forEach((peer, index) => {
      // arco inferior (en U) bajo el orquestador, espaciado uniforme
      const angle = Math.PI + (Math.PI * (index + 0.5)) / peers.length;
      pos[peer.id] = { x: cx + rx * Math.cos(angle), y: cy - ry * Math.sin(angle) };
    });
    const radius = 19;
    const toward = (from, to, gap) => {
      const dx = to.x - from.x;
      const dy = to.y - from.y;
      const d = Math.hypot(dx, dy) || 1;
      return { x: to.x - (dx / d) * gap, y: to.y - (dy / d) * gap, sx: from.x + (dx / d) * gap, sy: from.y + (dy / d) * gap };
    };
    peers.forEach((peer) => {
      const p = pos[peer.id];
      appendSvg(svg, 'line', { x1: orch.x, y1: orch.y + 14, x2: p.x, y2: p.y - radius, class: 'topo-control' });
    });
    if (aggregator && pos[aggregator]) {
      peers.forEach((peer) => {
        if (peer.id === aggregator) return;
        const t = toward(pos[peer.id], pos[aggregator], radius + 3);
        const missing = peer.last_round_status && !['ok', '—'].includes(peer.last_round_status);
        appendSvg(svg, 'line', { x1: t.sx, y1: t.sy, x2: t.x, y2: t.y, class: `topo-update${missing ? ' is-missing' : ''}`, 'marker-end': 'url(#arrow-update)' });
      });
    }
    // traspaso del momento (FedAvgM): en curso (holder -> agregador elegido) o el de la ultima ronda
    const holder = peers.find((peer) => peer.is_holder);
    let handoff = null;
    if (holder && aggregator && holder.id !== aggregator) handoff = [holder.id, aggregator];
    else if (last.handoff === 'received' && last.state_holder && last.state_holder !== last.aggregator) {
      handoff = [last.state_holder, last.aggregator];
    }
    if (run.method === 'fedavgm' && handoff && pos[handoff[0]] && pos[handoff[1]]) {
      const a = pos[handoff[0]];
      const b = pos[handoff[1]];
      // por dentro de la U (zona libre entre el orquestador y los peers)
      const mx = (a.x + b.x) / 2;
      const top = Math.min(a.y, b.y);
      const ctrl = { x: mx, y: Math.max(orch.y + 40, top - 70) };
      const sa = toward(ctrl, a, radius + 2);
      const sb = toward(ctrl, b, radius + 4);
      appendSvg(svg, 'path', { d: `M ${sa.x} ${sa.y} Q ${ctrl.x} ${ctrl.y} ${sb.x} ${sb.y}`, class: 'topo-handoff', 'marker-end': 'url(#arrow-handoff)' });
      appendSvg(svg, 'text', { x: mx, y: (ctrl.y + top) / 2 - 2, 'text-anchor': 'middle', class: 'topo-sub topo-handoff-label' },
        `momento ${shortId(handoff[0])} → ${shortId(handoff[1])}`);
    }
    appendSvg(svg, 'rect', { x: orch.x - 52, y: orch.y - 14, width: 104, height: 28, rx: 6, class: 'topo-node is-orchestrator' });
    appendSvg(svg, 'text', { x: orch.x, y: orch.y + 4, 'text-anchor': 'middle', class: 'topo-label is-light' }, 'Orquestador');
    peers.forEach((peer) => {
      const p = pos[peer.id];
      const classes = ['topo-node'];
      if (peer.id === aggregator) classes.push('is-aggregator');
      if (peer.connection === 'disconnected' || peer.unreachable) classes.push('is-down');
      if (peer.degraded) classes.push('is-degraded');
      const circle = appendSvg(svg, 'circle', { cx: p.x, cy: p.y, r: radius, class: classes.join(' ') });
      if (peer.id !== aggregator) circle.setAttribute('style', `stroke:${colors[peer.id]}`);
      appendSvg(svg, 'text', { x: p.x, y: p.y + 3.5, 'text-anchor': 'middle', class: `topo-label${peer.id === aggregator ? ' is-light' : ''}` }, shortId(peer.id));
      const sub = [];
      if (Number.isFinite(peer.bw_mbps)) sub.push(`${peer.bw_mbps.toFixed(peer.bw_mbps < 10 ? 1 : 0)} Mbps`);
      else if (Number.isFinite(peer.rtt_ms)) sub.push(`RTT ${peer.rtt_ms.toFixed(1)} ms`);
      if (peer.degraded) sub.push('÷40');
      if (peer.unreachable) sub.push('no alcanzable');
      appendSvg(svg, 'text', { x: p.x, y: p.y + radius + 12, 'text-anchor': 'middle', class: 'topo-sub' }, sub.join(' · '));
      if (peer.id === aggregator) {
        appendSvg(svg, 'text', { x: p.x, y: p.y + radius + 22, 'text-anchor': 'middle', class: 'topo-sub topo-agg-label' }, 'AGREGADOR');
      }
    });
    container.append(svg);
    const legend = document.createElement('div');
    legend.className = 'topo-legend';
    legend.innerHTML = '<span><i></i>update → agregador</span><span><i class="is-control"></i>control (round_plan)</span>'
      + (run.method === 'fedavgm' ? '<span><i class="is-handoff"></i>traspaso del momento</span>' : '');
    container.append(legend);
    document.getElementById('topology-caption').textContent = aggregator
      ? `Ronda ${run.current_round || '—'}: ${aggregator} agrega · ${POLICY_NAMES[run.policy] || run.policy}`
      : 'Orquestador (control) y peers (datos); el agregador cambia cada ronda';
  }

  function renderTimeline(data, colors) {
    const container = document.getElementById('aggregator-timeline');
    const legend = document.getElementById('timeline-legend');
    container.replaceChildren();
    legend.replaceChildren();
    const run = data.run || {};
    const metrics = (data.metrics || []).filter((row) => row.aggregator);
    if (run.architecture !== 'semi' || (metrics.length === 0 && !run.current_aggregator)) {
      const empty = document.createElement('p');
      empty.className = 'empty-state';
      empty.textContent = run.architecture === 'cenfl'
        ? 'Solo aplica al semidescentralizado.'
        : 'Cada ronda aparecerá con el color de su agregador.';
      container.append(empty);
      document.getElementById('timeline-label').textContent = '—';
      return;
    }
    const counts = {};
    metrics.forEach((row) => {
      counts[row.aggregator] = (counts[row.aggregator] || 0) + 1;
      const cell = document.createElement('span');
      const failed = row.aggregated !== 1;
      cell.className = `timeline-cell${failed ? ' is-failed' : ''}`;
      cell.style.background = colors[row.aggregator] || 'var(--muted)';
      cell.innerHTML = `${failed ? '✕' : row.round}<small>${shortId(row.aggregator)}</small>`;
      const parts = [`Ronda ${row.round}: ${row.aggregator}`];
      if (failed) parts.push(`falló (${row.failed_reason || 'sin reporte'})`);
      if (Number.isFinite(row.duration_s)) parts.push(`${row.duration_s.toFixed(2)} s`);
      if (Number.isFinite(row.reward)) parts.push(`r = ${row.reward.toFixed(3)}`);
      if (row.handoff) parts.push(`handoff: ${row.handoff}`);
      cell.title = parts.join(' · ');
      if (row.handoff === 'received' || row.handoff === 'lost' || row.handoff === 'lost_no_model') {
        const dot = document.createElement('i');
        dot.className = `handoff-dot${row.handoff === 'received' ? '' : ' is-lost'}`;
        cell.append(dot);
      }
      container.append(cell);
    });
    const lastRound = metrics.length ? metrics[metrics.length - 1].round : 0;
    if (run.status === 'running' && run.current_aggregator && (run.current_round || 0) > lastRound) {
      const cell = document.createElement('span');
      cell.className = 'timeline-cell is-current';
      cell.style.background = colors[run.current_aggregator] || 'var(--muted)';
      cell.style.opacity = '0.55';
      cell.innerHTML = `${run.current_round}<small>${shortId(run.current_aggregator)}</small>`;
      cell.title = `Ronda ${run.current_round} en curso: agrega ${run.current_aggregator}`;
      container.append(cell);
    }
    Object.keys(colors).sort().forEach((id) => {
      const item = document.createElement('span');
      const swatch = document.createElement('i');
      swatch.style.background = colors[id];
      item.append(swatch, document.createTextNode(`${id} · ${counts[id] || 0}`));
      legend.append(item);
    });
    if (run.method === 'fedavgm') {
      const item = document.createElement('span');
      item.innerHTML = '<i style="background:var(--coral);border-radius:50%"></i>momento recibido';
      legend.append(item);
    }
    const changes = data.comm ? data.comm.aggregator_changes : 0;
    document.getElementById('timeline-label').textContent = `${metrics.length} rondas · ${changes} cambios`;
  }

  const peerStatusLabels = {
    awaiting: 'esperando', connected: 'conectado', ready: 'listo', reconnected: 'reconectado', disconnected: 'desconectado',
  };

  function renderPeerTable(data, colors) {
    const container = document.getElementById('live-clients');
    container.replaceChildren();
    const run = data.run || {};
    const peers = data.clients || [];
    document.getElementById('client-count-label').textContent = `${peers.length} ${peers.length === 1 ? 'peer' : 'peers'}`;
    if (peers.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'empty-state';
      empty.textContent = 'Los peers aparecerán al registrarse ante el orquestador.';
      container.append(empty);
      return;
    }
    const bandit = run.policy === 'bandit';
    const table = document.createElement('table');
    table.className = 'peer-table';
    const showBw = peers.some((peer) => Number.isFinite(peer.bw_mbps));
    const head = ['Peer', 'Estado', showBw ? 'Mbps' : 'RTT ms', 'Agregó'].concat(bandit ? ['r̄', 'N', 'UCB'] : ['Última ronda']);
    table.innerHTML = `<thead><tr>${head.map((h) => `<th>${h}</th>`).join('')}</tr></thead>`;
    const body = document.createElement('tbody');
    peers.forEach((peer) => {
      const tr = document.createElement('tr');
      if (peer.is_aggregator) tr.className = 'is-aggregator';
      const tags = [];
      if (peer.is_aggregator) tags.push('<span class="peer-tag is-agg">agrega</span>');
      if (peer.is_holder && run.method === 'fedavgm') tags.push('<span class="peer-tag is-holder">momento</span>');
      if (peer.degraded) tags.push('<span class="peer-tag is-bad">degradado</span>');
      if (peer.unreachable) tags.push('<span class="peer-tag is-bad">no alcanzable</span>');
      const num = (v, d = 3) => (Number.isFinite(v) ? v.toFixed(d) : '—');
      const cells = [
        `<span class="peer-swatch" style="background:${colors[peer.id]}"></span>${peer.id}${tags.join('')}`,
        peerStatusLabels[peer.connection] || peer.connection,
        showBw ? (Number.isFinite(peer.bw_mbps) ? peer.bw_mbps.toFixed(1) : '—')
          : (Number.isFinite(peer.rtt_ms) ? peer.rtt_ms.toFixed(1) : '—'),
        String(peer.times_aggregator || 0),
      ].concat(bandit
        ? [num(peer.mean_reward), num(peer.n_eff, 2), num(peer.ucb)]
        : [peer.last_round == null ? '—' : `R${peer.last_round} · ${peer.last_round_status}`]);
      tr.innerHTML = cells.map((c) => `<td>${c}</td>`).join('');
      body.append(tr);
    });
    table.append(body);
    container.append(table);
  }

  function renderLiveState(data) {
    const run = data.run || {};
    renderRunStatus(run.status || 'idle');
    const metrics = data.metrics || [];
    const latest = metrics[metrics.length - 1] || {};
    const currentRound = run.current_round || 0;
    const total = run.rounds_total || 0;
    const semi = run.architecture === 'semi';
    const failed = (run.rounds_attempted || 0) - (run.rounds_completed || 0);
    document.getElementById('live-round').textContent = total
      ? `${run.rounds_completed || 0}/${total}` : (run.id ? String(run.rounds_completed || 0) : '—');
    document.getElementById('live-progress').textContent = run.status === 'idle'
      ? 'Esperando ejecución'
      : `agregadas · intento ${currentRound}${failed > 0 ? ` · ${failed} fallida${failed > 1 ? 's' : ''}` : ''}`;
    document.getElementById('live-accuracy').textContent = percent(latest.test_accuracy);
    document.getElementById('live-auc').textContent = Number.isFinite(latest.test_auc_macro)
      ? `AUC ${latest.test_auc_macro.toFixed(3)}` : 'Modelo global';
    document.getElementById('live-f1').textContent = percent(latest.test_f1_macro);
    document.getElementById('live-method').textContent = run.id
      ? `${DATASET_NAMES[run.dataset] || run.dataset} · ${METHOD_NAMES[run.method] || run.method}` : 'Modelo global';
    document.getElementById('live-aggregator').textContent = semi ? (run.current_aggregator || latest.aggregator || '—') : (run.id ? 'fijo' : '—');
    document.getElementById('live-policy').textContent = semi
      ? `${POLICY_NAMES[run.policy] || run.policy}${data.comm ? ` · ${data.comm.aggregator_changes} cambios` : ''}`
      : (run.id ? 'CenFL: coordinador central' : 'Política');
    if (semi && data.comm) {
      document.getElementById('live-bytes').textContent = formatKb(data.comm.bytes_data);
      document.getElementById('live-bytes-detail').textContent =
        `handoff ${formatKb(data.comm.bytes_handoff)} · control ${formatKb(data.comm.bytes_control)}`;
    } else {
      document.getElementById('live-bytes').textContent = '—';
      document.getElementById('live-bytes-detail').textContent = 'Updates + global + handoff';
    }
    const peers = data.clients || [];
    document.getElementById('live-connected').textContent = run.id ? `${run.active_clients || 0}/${run.clients_total || peers.length || 0}` : '—';
    const unreachable = peers.filter((peer) => peer.unreachable).length;
    document.getElementById('live-client-summary').textContent = !run.id
      ? 'Sin peers registrados'
      : unreachable ? `${unreachable} no alcanzable(s) por todos` : 'Conexiones actuales';
    const colors = peerColorMap(peers.map((peer) => peer.id));
    renderTopology(data, colors);
    renderTimeline(data, colors);
    renderCharts(metrics, run.clients_total || peers.length || 0);
    document.querySelector('.live-detail-grid').classList.toggle('is-semi', semi);
    document.querySelector('.semi-grid').hidden = run.architecture === 'cenfl';
    if (semi) renderPeerTable(data, colors);
    else renderClients(peers);
    renderEvents(data.events || []);
    renderPartition(data.partition);
    renderFinal(data);
    renderProcesses(data.processes);
    document.getElementById('live-data-error').textContent = data.data_error || '';
    const where = `phase2_hardware_semifl\\results\\${run.id}`;
    if (run.error) setRunMessage(run.error, 'error');
    else if (run.status === 'running' && metrics.length === 0 && semi) {
      setRunMessage('Preparando: carga del dataset, particiones, malla segura y verificación de conectividad…', 'success');
    } else if ((run.status === 'running' || run.status === 'watching') && semi) {
      const who = run.current_aggregator ? `, agrega ${run.current_aggregator}` : '';
      setRunMessage(`En curso: ronda ${currentRound}${who}. ${run.mode === 'watch' ? 'Observando ' + where + '.' : ''}`, 'success');
    } else if (run.status === 'completed') {
      const summary = run.summary || {};
      const acc = Number.isFinite(summary.final_test_accuracy) ? ` · accuracy ${(summary.final_test_accuracy * 100).toFixed(1)}%` : '';
      setRunMessage(`Ejecución ${run.id} finalizada: ${run.rounds_completed || 0} rondas${acc}. Resultados en ${where}.`, 'success');
    } else if (run.status === 'aborted') setRunMessage(`Ejecución abortada: ${run.summary?.aborted || 'se agotaron los reintentos.'}`, 'error');
  }

  // ------------------------------------------------------------------ modos, presets y comandos
  function setRunMode(mode) {
    runMode = mode;
    document.body.classList.toggle('peer-only', mode === 'watch' && watchRole() === 'peer');
    document.querySelectorAll('[data-run-mode]').forEach((tab) => {
      const active = tab.dataset.runMode === mode;
      tab.classList.toggle('is-active', active);
      tab.setAttribute('aria-selected', String(active));
    });
    document.querySelectorAll('.run-mode-panel').forEach((panel) => {
      panel.hidden = panel.dataset.runPanel !== mode;
    });
    if (mode === 'watch') {
      refreshWatchList();
      loadEnvironment();
      updateRoleFields();
    }
    renderRunStatus(liveRunStatus);
    updateRunPanel();
  }

  function updateRunPanel() {
    const config = readConfig();
    const chips = document.getElementById('run-config-chips');
    if (chips) {
      const items = [
        [DATASET_NAMES[config.dataset], false],
        [config.scheme === 'iid' ? 'IID' : `Dirichlet α ${config.alpha}`, false],
        [METHOD_NAMES[config.method] + (config.method === 'fedprox' ? ` μ ${config.mu}` : config.method === 'fedavgm' ? ` β ${config.server_momentum} · ${config.momentum_handoff}` : ''), true],
        [POLICY_NAMES[config.policy], true],
        [`${config.n_clients} peers × ${config.rounds} rondas`, false],
        [`lr ${config.lr}`, false],
      ];
      chips.innerHTML = items.map(([text, accent]) => `<span class="run-chip${accent ? ' is-accent' : ''}">${text}</span>`).join('');
    }
    document.getElementById('net-degrade-round').disabled = !document.getElementById('net-degrade-on').checked;
    document.getElementById('net-fail-round').disabled = !document.getElementById('net-fail-on').checked;
    const ip = document.getElementById('watch-ip').value.trim() || '<IP_BRYAN>';
    const runName = document.getElementById('watch-run').value.trim() || 'demo_revision';
    const extra = [];
    if (config.scheme === 'noniid') extra.push(`--scheme noniid --alpha ${config.alpha} --min-js 0`);
    if (config.lr !== 0.1) extra.push(`--lr ${config.lr}`);
    if (config.method === 'fedprox') extra.push(`--mu ${config.mu}`);
    if (config.method === 'fedavgm') extra.push(`--server-momentum ${config.server_momentum} --momentum-handoff ${config.momentum_handoff}`);
    const dsFlags = config.dataset === 'agnews' ? ` --dataset agnews --hash-dim ${config.hash_dim}` : ` --dataset ${config.dataset}`;
    document.getElementById('cmd-orq').textContent =
      `python -m master_edge.run_orquestador --n-clients ${config.n_clients}${dsFlags} --method ${config.method} --policy ${config.policy}`
      + ` --rounds ${config.rounds} --round-timeout ${Math.max(config.round_timeout, 30)} ${extra.join(' ')} --run-name ${runName}`.replace(/\s+/g, ' ');
    const bk = document.getElementById('watch-backup-ip').value.trim();
    const rflag = bk ? ` --respaldo ${/:\d+$/.test(bk) ? bk : `${bk}:8082`}` : '';
    document.getElementById('cmd-peer-host').textContent =
      `python -m worker_node.run_peer --id BRYAN --master ${ip} --listen 8081 --advertise ${ip}${dsFlags}${rflag}`;
    document.getElementById('cmd-peer').textContent =
      `python -m worker_node.run_peer --id <TU_ID> --master ${ip} --advertise <TU_IP>${dsFlags}${rflag}`;
    document.getElementById('cmd-backup').textContent =
      `${document.getElementById('cmd-orq').textContent} --id MASTER2 --port 8082 --respaldo-de ${ip}:8080`;
  }

  async function refreshWatchList() {
    if (!backendAvailable) return;
    try {
      const response = await fetch('/api/results', { cache: 'no-store' });
      const { results } = await response.json();
      const list = document.getElementById('watch-options');
      list.replaceChildren();
      results.forEach((item) => {
        const option = document.createElement('option');
        option.value = item.run;
        option.label = `${item.dataset} · ${item.method} · ${item.policy || 'fija'}${item.finished ? ' · terminada' : ' · en curso'}`;
        list.append(option);
      });
      document.getElementById('watch-list-hint').textContent = results.length
        ? `${results.length} ejecuciones en results/. Escribe un run-name nuevo para esperar una demo que aún no arrancó.`
        : 'Aún no hay ejecuciones en results/. Escribe el run-name que usará el orquestador.';
    } catch (error) {
      document.getElementById('watch-list-hint').textContent = `No se pudo listar results/: ${error.message}`;
    }
  }

  const PRESETS = {
    agente: {
      form: { execution_mode: 'simulation', dataset: 'bank', method: 'fedavg', policy: 'bandit', scheme: 'iid',
        n_clients: 5, rounds: 25, lr: 0.1, round_timeout: 8, round_retries: 2, retry_interval: 0.5, round_delay: 0.3,
        sim_bw_min: 0.1, sim_bw_max: 10, bandit_c: 0.05, bandit_gamma: 0.95, reward_beta: 0.1 },
      net: { hetero: true, degrade: 12, fail: 6 },
      message: 'Preset: el agente D-UCB aprende qué peer conviene; en la ronda 6 cae el agregador y desde la 12 se degrada el más rápido.',
    },
    handoff: {
      form: { execution_mode: 'simulation', dataset: 'diabetes', method: 'fedavgm', momentum_handoff: 'transfer',
        server_momentum: 0.9, policy: 'rr', scheme: 'noniid', alpha: 0.5, min_js: 0, n_clients: 5, rounds: 15, lr: 0.1,
        round_timeout: 10, round_retries: 1, round_delay: 0.3, sim_bw_min: 0.1, sim_bw_max: 10 },
      net: { hetero: true, degrade: null, fail: null },
      message: 'Preset: FedAvgM con Round-Robin. En cada cambio de agregador el anterior le pasa el momento (flecha naranja).',
    },
    noniid: {
      form: { execution_mode: 'simulation', dataset: 'agnews', method: 'fedavgm', momentum_handoff: 'transfer',
        server_momentum: 0.9, policy: 'bandit', scheme: 'noniid', alpha: 0.1, min_js: 0, n_clients: 5, rounds: 20, lr: 1,
        hash_dim: 2048, round_timeout: 20, round_retries: 1, round_delay: 0, sim_bw_min: 3, sim_bw_max: 300 },
      net: { hetero: true, degrade: null, fail: null },
      message: 'Preset: AG News con α = 0.1. FedAvgM llega a F1 ≈ 0.6 donde FedAvg se queda en ≈ 0.43 (ver la grilla).',
    },
  };

  function applyPreset(name) {
    const preset = PRESETS[name];
    loadFields(preset.form);
    document.getElementById('net-hetero').checked = preset.net.hetero;
    document.getElementById('net-degrade-on').checked = preset.net.degrade !== null;
    if (preset.net.degrade !== null) document.getElementById('net-degrade-round').value = preset.net.degrade;
    document.getElementById('net-fail-on').checked = preset.net.fail !== null;
    if (preset.net.fail !== null) document.getElementById('net-fail-round').value = preset.net.fail;
    persistAndRender();
    setRunMessage(preset.message, 'success');
  }

  // ------------------------------------------------------------------ procesos reales, particion y modelo final
  function escapeHtml(text) {
    return String(text ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  const KIND_LABELS = { orquestador: 'Orquestador', peer: 'Peer', baseline: 'Línea base', grilla: 'Grilla', politicas: 'Políticas' };

  function processCard(proc) {
    const card = document.createElement('div');
    card.className = `process-card${proc.running ? ' is-running' : proc.returncode === 0 ? ' is-done' : ' is-failed'}`;
    const state = proc.running ? 'en ejecución' : proc.returncode === 0 ? 'terminado' : `terminó con código ${proc.returncode}`;
    card.innerHTML = `<div class="process-head"><strong>${escapeHtml(KIND_LABELS[proc.kind] || proc.kind)}`
      + `${proc.meta && proc.meta.id ? ' · ' + escapeHtml(proc.meta.id) : ''}</strong><span>${state}</span></div>`
      + `<pre class="process-log">${escapeHtml((proc.log_tail || []).slice(-12).join('\n')) || '…'}</pre>`;
    if (proc.running) {
      const stop = document.createElement('button');
      stop.type = 'button';
      stop.className = 'button button-quiet button-small';
      stop.textContent = 'Detener';
      stop.addEventListener('click', async () => {
        try { await postJson('/api/process/stop', { name: proc.name }); } catch (error) { setRunMessage(error.message, 'error'); }
      });
      card.querySelector('.process-head').append(stop);
    }
    return card;
  }

  function renderProcesses(processes) {
    const previous = lastProcesses;
    lastProcesses = processes || [];
    const list = document.getElementById('process-list');
    list.replaceChildren(...lastProcesses.filter((p) => p.kind === 'orquestador' || p.kind === 'peer').map(processCard));
    document.querySelectorAll('[data-process-slot]').forEach((slot) => {
      const proc = lastProcesses.find((p) => p.kind === slot.dataset.processSlot);
      slot.replaceChildren(...(proc ? [processCard(proc)] : []));
    });
    const finished = lastProcesses.filter((p) => !p.running && ['baseline', 'grilla', 'politicas'].includes(p.kind)
      && previous.some((q) => q.name === p.name && q.running));
    if (finished.length) loadExperiments();
    renderRunStatus(liveRunStatus);
  }

  function renderPartition(partition) {
    const view = document.getElementById('partition-view');
    view.replaceChildren();
    if (!partition || !partition.peers || !partition.peers.length) {
      view.innerHTML = '<p class="empty-state">Cada peer con su histograma de clases y su divergencia JS respecto del total.</p>';
      document.getElementById('partition-label').textContent = '—';
      return;
    }
    const classColors = ['var(--violet)', 'var(--accent)', 'var(--coral)', '#2f7d8c'];
    const meanJs = partition.peers.reduce((acc, p) => acc + (p.js || 0) * (p.n || 0), 0)
      / Math.max(1, partition.peers.reduce((acc, p) => acc + (p.n || 0), 0));
    document.getElementById('partition-label').textContent =
      `${partition.scheme === 'iid' ? 'IID' : 'Dirichlet'} · JS media ${meanJs.toFixed(3)}`;
    partition.peers.forEach((peer) => {
      const total = peer.hist.reduce((a, b) => a + b, 0) || 1;
      const row = document.createElement('div');
      row.className = 'partition-row';
      row.innerHTML = `<span class="partition-id">${escapeHtml(peer.id)}</span>`
        + `<span class="partition-bar">${peer.hist.map((h, k) => `<i style="width:${(100 * h) / total}%;background:${classColors[k % classColors.length]}" title="${escapeHtml(partition.classes[k])}: ${h}"></i>`).join('')}</span>`
        + `<span class="partition-meta">${peer.n} · JS ${(peer.js ?? 0).toFixed(3)}</span>`;
      view.append(row);
    });
    const legend = document.createElement('div');
    legend.className = 'chart-legend';
    legend.innerHTML = partition.classes.map((c, k) => `<span><i style="background:${classColors[k % classColors.length]}"></i>${escapeHtml(c)}</span>`).join('');
    view.append(legend);
  }

  const pctNodo = (v, d = 1) => (Number.isFinite(v) ? `${(100 * v).toFixed(d)}%` : '—');

  function renderPeerNode(est) {
    const view = document.getElementById('peer-node-view');
    const phase = document.getElementById('peer-node-phase');
    if (!est) {
      phase.textContent = '—';
      view.innerHTML = '<p class="empty-state">Al conectar tu peer verás aquí la configuración que eligió el orquestador'
        + ' y la proporción y calidad de TUS datos.</p>';
      return;
    }
    phase.textContent = `${est.phase || '—'} · orquestador ${est.orchestrator || '—'} · modelo v${est.model_version ?? '—'}`;
    const ex = est.experiment || {};
    const q = est.quality || {};
    const metodo = METHOD_NAMES[ex.method] || ex.method || '—';
    const extraMetodo = ex.method === 'fedprox' ? ` (μ ${ex.mu})` : (ex.method === 'fedavgm' ? ` (β ${ex.server_momentum})` : '');
    const politica = (POLICY_NAMES[ex.policy] || ex.policy || '—') + (ex.fixed_aggregator ? ` → ${ex.fixed_aggregator}` : '');
    const conf = ex.policy ? [
      ['Experimento', ex.run], ['Dataset', DATASET_NAMES[ex.dataset] || ex.dataset],
      ['Distribución', ex.scheme === 'iid' ? 'IID' : `Dirichlet non-IID · α ${ex.alpha}`],
      ['Agregación', metodo + extraMetodo], ['Selección del agregador', politica],
      ['Rondas / peers', `${ex.rounds} / ${ex.n_clients} (mín. ${ex.min_clients})`],
      ['Entrenamiento local', `${ex.local_epochs} épocas · batch ${ex.batch_size} · lr ${ex.lr}`],
    ] : [];
    const colores = ['var(--violet)', 'var(--accent)', 'var(--coral)', '#2f7d8c'];
    const clases = q.class_names || [];
    const barra = (valores) => `<span class="partition-bar">${(valores || []).map((v, k) => `<i style="width:${100 * v}%;background:${colores[k % colores.length]}" title="${escapeHtml(clases[k] || '')}: ${pctNodo(v)}"></i>`).join('')}</span>`;
    const desbalance = q.imbalance_ratio == null ? (q.classes_missing?.length ? `∞ (falta ${q.classes_missing.join(', ')})` : '—') : `${q.imbalance_ratio} : 1`;
    const jsTxt = Number.isFinite(q.js_vs_global)
      ? `${q.js_vs_global.toFixed(3)} ${q.js_vs_global < 0.02 ? '(≈ distribución global)' : q.js_vs_global < 0.1 ? '(sesgo moderado)' : '(sesgo alto)'}` : '—';
    const calidad = q.n ? [
      ['Muestras', `${q.n}${Number.isFinite(q.share) ? ` · ${pctNodo(q.share)} del total (${ex.n_total})` : ''}`],
      ...clases.map((c, k) => [`Clase ${c}`, `${q.hist[k]} · ${pctNodo(q.pct[k])}${q.global_pct ? ` (global ${pctNodo(q.global_pct[k])})` : ''}`]),
      ['Divergencia JS vs. global', jsTxt],
      ['Desbalance (mayor : menor)', desbalance],
      ['Entropía de etiquetas', `${q.label_entropy} (1 = clases parejas)`],
      ['Filas duplicadas', q.duplicates == null ? '—' : `${q.duplicates} (${pctNodo(q.duplicates_pct)})`],
    ] : [];
    const tabla = (filas) => `<dl class="peer-node-list">${filas.map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(String(v ?? '—'))}</dd>`).join('')}</dl>`;
    const rondas = (est.rounds || []).slice(-8).reverse();
    const filasRondas = rondas.map((r) => `<tr><td>${r.round}</td><td>${r.role === 'agregador' ? '<strong>agregador</strong>' : escapeHtml(r.aggregator)}</td>`
      + `<td>${pctNodo(r.acc_before)} → ${pctNodo(r.acc_after)}</td><td>${Number.isFinite(r.train_loss) ? r.train_loss.toFixed(4) : '—'}</td></tr>`).join('');
    view.innerHTML = `<div class="peer-node-grid">`
      + `<div><h5>Configuración (la eligió el orquestador)</h5>${conf.length ? tabla(conf) : '<p class="empty-state">Esperando al orquestador…</p>'}</div>`
      + `<div><h5>Mis datos: proporción y calidad</h5>${q.n ? `<div class="peer-node-bars"><span>Mis datos</span>${barra(q.pct)}`
        + `${q.global_pct ? `<span>Global</span>${barra(q.global_pct)}` : ''}</div>${tabla(calidad)}` : '<p class="empty-state">Esperando la partición…</p>'}</div>`
      + `</div>`
      + (rondas.length ? `<h5>Mis últimas rondas</h5><table class="peer-node-rounds"><thead><tr><th>Ronda</th><th>Agregador</th>`
        + `<th>Acc. local antes → después</th><th>Pérdida</th></tr></thead><tbody>${filasRondas}</tbody></table>` : '');
  }

  async function refreshPeerNode() {
    if (!backendAvailable || runMode !== 'watch' || watchRole() === 'observe') return;
    const myId = document.getElementById('watch-id').value.trim();
    if (!myId) {
      renderPeerNode(null);
      return;
    }
    try {
      const response = await fetch(`/api/peer_status?id=${encodeURIComponent(myId)}`, { cache: 'no-store' });
      renderPeerNode((await response.json()).status);
    } catch {
      /* el servidor puede estar reiniciando */
    }
  }

  function renderFinal(data) {
    const view = document.getElementById('final-view');
    const run = data.run || {};
    const summary = run.summary;
    if (!run.id || !summary || run.status === 'running' || run.status === 'watching') {
      view.innerHTML = `<p class="empty-state">${run.id ? 'Disponible al terminar la ejecución.' : 'Al terminar: métricas en test, matriz de confusión y descarga del modelo.'}</p>`;
      document.getElementById('final-label').textContent = run.id ? 'en curso' : '—';
      return;
    }
    document.getElementById('final-label').textContent = `versión ${summary.final_model_version ?? '—'}`;
    const cm = summary.final_confusion_matrix || [];
    const classes = (data.partition && data.partition.classes) || cm.map((_, k) => `c${k}`);
    const max = Math.max(1, ...cm.flat());
    const matrix = cm.length
      ? `<table class="confusion"><thead><tr><th>real \\ pred</th>${classes.map((c) => `<th>${escapeHtml(c)}</th>`).join('')}</tr></thead><tbody>`
        + cm.map((row, i) => `<tr><th>${escapeHtml(classes[i])}</th>${row.map((v) => `<td style="background:rgb(189 30 122 / ${(0.08 + 0.75 * v / max).toFixed(2)})">${v}</td>`).join('')}</tr>`).join('')
        + '</tbody></table>' : '';
    const metric = (label, v, pct = true) => `<div><span>${label}</span><strong>${Number.isFinite(v) ? (pct ? `${(v * 100).toFixed(1)}%` : v.toFixed(3)) : '—'}</strong></div>`;
    const dl = (file, label) => `<a class="button button-secondary button-small" href="/api/download?run=${encodeURIComponent(run.id)}&file=${encodeURIComponent(file)}">${label}</a>`;
    view.innerHTML = `<div class="final-metrics">${metric('Accuracy', summary.final_test_accuracy)}${metric('F1 macro', summary.final_test_f1_macro)}`
      + `${metric('AUC', summary.final_test_auc_macro, false)}${metric('Pérdida', summary.final_test_loss, false)}</div>`
      + matrix
      + `<div class="download-row">${data.has_model ? dl('checkpoints/latest.npz', 'Modelo (.npz)') : ''}${dl('summary.json', 'summary.json')}${dl('global_metrics.csv', 'Métricas por ronda')}</div>`;
  }

  async function loadEnvironment() {
    try {
      const response = await fetch('/api/environment', { cache: 'no-store' });
      const env = await response.json();
      const ipInput = document.getElementById('watch-ip');
      envIp = env.ip && !env.ip.startsWith('127.') ? env.ip : '';
      if (!ipInput.value && envIp && watchRole() === 'orq') ipInput.value = envIp;
      const myIpInput = document.getElementById('watch-myip');
      if (!myIpInput.value && envIp) myIpInput.value = envIp;
      const ids = (env.keys.private_ids || []).filter((id) => id !== 'MASTER' && id !== 'MASTER2');
      document.getElementById('key-options').innerHTML = ids.map((id) => `<option value="${escapeHtml(id)}"></option>`).join('');
      const idInput = document.getElementById('watch-id');
      if (!idInput.value && ids.length === 1) idInput.value = ids[0];
      const missing = Object.entries(env.datasets).filter(([, ok]) => !ok).map(([n]) => n);
      const hasMaster = (env.keys.private_ids || []).includes('MASTER');
      const hasMaster2 = (env.keys.private_ids || []).includes('MASTER2');
      document.getElementById('env-status').innerHTML =
        `Claves en esta PC: <strong>${escapeHtml((env.keys.private_ids || []).join(', ') || 'ninguna')}</strong> · `
        + `${env.keys.authorized} públicas en authorized.txt${env.keys.authorized < 6 ? ' (la malla necesita las 6)' : ''}`
        + `${watchRole() === 'orq' && !hasMaster ? ' · <em>falta keys/MASTER.key para ser orquestador</em>' : ''}`
        + `${watchRole() === 'backup' && !hasMaster2 ? ' · <em>falta keys/MASTER2.key para ser respaldo</em>' : ''}`
        + `${missing.length ? ` · faltan datos: ${escapeHtml(missing.join(', '))}` : ''}`;
      updateRunPanel();
    } catch (error) {
      document.getElementById('env-status').textContent = `No se pudo leer el entorno: ${error.message}`;
    }
  }

  function updateRoleFields() {
    const role = watchRole();
    // Solo el orquestador (y su respaldo) configuran el experimento: el peer no ve el formulario
    document.body.classList.toggle('peer-only', runMode === 'watch' && role === 'peer');
    document.querySelectorAll('[data-role-show]').forEach((el) => {
      el.hidden = !el.dataset.roleShow.split(' ').includes(role);
    });
    document.getElementById('watch-ip-label').textContent = role === 'peer' ? 'IP del orquestador (Bryan)'
      : (role === 'backup' ? 'IP del orquestador principal' : 'IP de esta PC (LAN)');
    document.getElementById('watch-own-peer-label').textContent =
      role === 'backup' ? 'Lanzar también mi peer (puerto 8080)' : 'Lanzar también mi peer (puerto 8081)';
    const ipInput = document.getElementById('watch-ip');
    if ((role === 'peer' || role === 'backup') && envIp && ipInput.value === envIp) ipInput.value = '';
    const myIpInput = document.getElementById('watch-myip');
    if (!myIpInput.value && envIp) myIpInput.value = envIp;
    if (role === 'orq' && !ipInput.value && envIp) ipInput.value = envIp;
    updateRunPanel();
    renderRunStatus(liveRunStatus);
  }

  // ------------------------------------------------------------------ resultados y comparacion
  let runsCatalog = [];
  let experimentsData = null;

  function seedsFrom(text) {
    const seeds = String(text).split(/[\s,;]+/).filter(Boolean).map(Number);
    if (!seeds.length || seeds.some((n) => !Number.isInteger(n) || n < 0)) throw new Error('Semillas: enteros separados por comas, p. ej. 1, 2, 3.');
    return seeds;
  }

  function checkedValues(containerId) {
    return Array.from(document.querySelectorAll(`#${containerId} input:checked`)).map((el) => el.value);
  }

  function datasetChecks(containerId, defaults) {
    const box = document.getElementById(containerId);
    box.innerHTML = ['bank', 'diabetes', 'agnews'].map((d) => `<label class="check-chip"><input type="checkbox" value="${d}"${defaults.includes(d) ? ' checked' : ''} /><span>${DATASET_NAMES[d]}</span></label>`).join('');
  }

  function table(columns, rows) {
    return `<table class="data-table"><thead><tr>${columns.map(([, label]) => `<th>${label}</th>`).join('')}</tr></thead><tbody>`
      + rows.map((row) => `<tr>${columns.map(([key, , fmt]) => `<td>${escapeHtml(fmt ? fmt(row[key], row) : row[key] ?? '—')}</td>`).join('')}</tr>`).join('')
      + '</tbody></table>';
  }

  const pct = (v) => (Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : '—');
  const dec = (v, d = 3) => (Number.isFinite(v) ? v.toFixed(d) : '—');

  async function loadRunsCatalog() {
    try {
      const response = await fetch('/api/results', { cache: 'no-store' });
      runsCatalog = (await response.json()).results || [];
    } catch (error) {
      runsCatalog = [];
    }
    const list = document.getElementById('compare-list');
    const checked = new Set(checkedValues('compare-list'));
    if (!runsCatalog.length) {
      list.innerHTML = '<p class="empty-state">Aún no hay ejecuciones en results/.</p>';
      return;
    }
    list.innerHTML = runsCatalog.map((r) => `<label class="compare-item"><input type="checkbox" value="${escapeHtml(r.run)}"${checked.has(r.run) ? ' checked' : ''} />`
      + `<span><strong>${escapeHtml(r.run)}</strong><small>${escapeHtml(DATASET_NAMES[r.dataset] || r.dataset)} · ${escapeHtml(METHOD_NAMES[r.method] || r.method)} · `
      + `${escapeHtml(POLICY_NAMES[r.policy] || r.policy || 'fija')}${r.finished ? '' : ' · en curso'}</small></span></label>`).join('');
    const watchList = document.getElementById('watch-options');
    watchList.innerHTML = runsCatalog.map((r) => `<option value="${escapeHtml(r.run)}"></option>`).join('');
  }

  async function runCompare() {
    const runs = checkedValues('compare-list');
    if (!runs.length) {
      document.getElementById('compare-table').innerHTML = '<p class="empty-state">Marca al menos una ejecución.</p>';
      return;
    }
    try {
      const { runs: data } = await postJson('/api/compare', { runs });
      const rows = data.map((r) => ({
        ...r,
        acc: r.summary?.final_test_accuracy, f1: r.summary?.final_test_f1_macro, auc: r.summary?.final_test_auc_macro,
        time: r.summary?.total_time_s, kb: r.summary?.bytes_data_total, changes: r.summary?.aggregator_changes,
        handoff: r.summary?.bytes_handoff_total, done: r.summary?.rounds_completed,
      }));
      document.getElementById('compare-table').innerHTML = table([
        ['run', 'Ejecución'], ['dataset', 'Dataset', (v) => DATASET_NAMES[v] || v], ['method', 'Método', (v) => METHOD_NAMES[v] || v],
        ['policy', 'Política', (v) => POLICY_NAMES[v] || v], ['scheme', 'Distribución', (v, r) => (v === 'noniid' ? `α ${r.alpha}` : v || '—')],
        ['done', 'Rondas'], ['acc', 'Accuracy', pct], ['f1', 'F1', pct], ['auc', 'AUC', (v) => dec(v)],
        ['time', 'Tiempo (s)', (v) => dec(v, 1)], ['kb', 'Datos (KB)', (v) => (Number.isFinite(v) ? (v / 1000).toFixed(1) : '—')],
        ['changes', 'Cambios', (v) => v ?? '—'], ['handoff', 'Handoff (KB)', (v) => (Number.isFinite(v) ? (v / 1000).toFixed(1) : '—')],
      ], rows);
      const series = (field) => data.map((r, k) => ({
        name: r.run.length > 24 ? `…${r.run.slice(-22)}` : r.run,
        color: PEER_COLORS[k % PEER_COLORS.length],
        values: r.series.map((p) => ({ round: p.round, value: Number.isFinite(p[field]) ? p[field] : NaN })),
      }));
      drawChart(document.getElementById('compare-acc'), series('test_accuracy'), { minimum: 0, maximum: 1, formatAxis: (v) => `${Math.round(v * 100)}%` });
      drawChart(document.getElementById('compare-f1'), series('test_f1_macro'), { minimum: 0, maximum: 1, formatAxis: (v) => `${Math.round(v * 100)}%` });
      const durs = data.flatMap((r) => r.series.map((p) => p.duration_s)).filter(Number.isFinite);
      drawChart(document.getElementById('compare-dur'), series('duration_s'), { minimum: 0, maximum: Math.max(0.1, ...durs) * 1.1, formatAxis: (v) => v.toFixed(1) });
    } catch (error) {
      document.getElementById('compare-table').innerHTML = `<p class="empty-state">${escapeHtml(error.message)}</p>`;
    }
  }

  function gallery(containerId, run, plots) {
    document.getElementById(containerId).innerHTML = (plots || []).map((name) => {
      const src = `/api/download?run=${encodeURIComponent(run)}&file=${encodeURIComponent(`plots/${name}`)}&t=${Date.now()}`;
      return `<figure><img src="${src}" alt="${escapeHtml(name)}" loading="lazy" /><figcaption>${escapeHtml(name)}</figcaption></figure>`;
    }).join('');
  }

  function renderGrid() {
    const select = document.getElementById('grid-select');
    const grids = experimentsData?.grids || [];
    const current = select.value;
    select.innerHTML = grids.map((g) => `<option value="${escapeHtml(g.dir)}">${escapeHtml(g.dir)} · ${g.n_runs} corridas</option>`).join('');
    if (grids.some((g) => g.dir === current)) select.value = current;
    const grid = grids.find((g) => g.dir === select.value);
    if (!grid) {
      document.getElementById('grid-table').innerHTML = '<p class="empty-state">No hay grillas en results/ todavía.</p>';
      document.getElementById('grid-plots').replaceChildren();
      return;
    }
    document.getElementById('grid-table').innerHTML = grid.resumen.length ? table([
      ['dataset', 'Dataset', (v) => DATASET_NAMES[v] || v], ['method', 'Método', (v) => METHOD_NAMES[v] || v],
      ['policy', 'Política', (v) => POLICY_NAMES[v] || v], ['scheme', 'Distribución', (v, r) => (v === 'noniid' ? `α ${r.alpha}` : v)],
      ['n_seeds', 'Semillas'], ['final_test_accuracy_mean', 'Accuracy', pct], ['final_test_f1_macro_mean', 'F1', pct],
      ['final_test_f1_macro_std', '± F1', (v) => dec(v)], ['final_test_auc_macro_mean', 'AUC', (v) => dec(v)],
      ['total_time_s_mean', 'Tiempo (s)', (v) => dec(v, 1)], ['bytes_handoff_total_mean', 'Handoff (KB)', (v) => (Number.isFinite(v) ? (v / 1000).toFixed(1) : '—')],
      ['aggregator_changes_mean', 'Cambios', (v) => dec(v, 1)],
    ], grid.resumen) : '<p class="empty-state">La grilla aún no tiene resumen: espera a que termine.</p>';
    gallery('grid-plots', grid.dir, grid.plots);
  }

  async function loadExperiments() {
    try {
      const response = await fetch('/api/experiments', { cache: 'no-store' });
      experimentsData = await response.json();
    } catch (error) {
      return;
    }
    const base = experimentsData.baseline || [];
    document.getElementById('baseline-table').innerHTML = base.length ? table([
      ['dataset', 'Dataset', (v) => DATASET_NAMES[v] || v], ['epochs', 'Épocas'], ['seeds', 'Semillas'], ['lr', 'lr'],
      ['test_accuracy_mean', 'Accuracy', pct], ['test_f1_macro_mean', 'F1 macro', pct], ['test_auc_macro_mean', 'AUC', (v) => dec(v)],
      ['test_loss_mean', 'Pérdida', (v) => dec(v)],
    ], base) : '<p class="empty-state">Sin resultados todavía: ejecuta la línea base.</p>';
    gallery('baseline-plots', 'baseline_tradicional', experimentsData.baseline_plots);
    const pol = experimentsData.policies || {};
    document.getElementById('policies-table').innerHTML = (pol.resumen || []).length
      ? table(Object.keys(pol.resumen[0]).map((k) => [k, k, (v) => (typeof v === 'number' ? dec(v, 2) : v)]), pol.resumen)
      : '<p class="empty-state">Sin resultados todavía: ejecuta la comparación.</p>';
    gallery('policies-plots', 'politicas', pol.plots);
    renderGrid();
  }

  async function startExperiment(kind) {
    try {
      let options = {};
      if (kind === 'baseline') {
        options = { datasets: checkedValues('baseline-datasets'), epochs: Number(document.getElementById('baseline-epochs').value),
          seeds: seedsFrom(document.getElementById('baseline-seeds').value) };
      } else if (kind === 'grilla') {
        options = { datasets: checkedValues('grid-datasets'), seeds: seedsFrom(document.getElementById('grid-seeds').value),
          rounds: Number(document.getElementById('grid-rounds').value) };
      }
      if ((kind === 'baseline' || kind === 'grilla') && !options.datasets.length) throw new Error('Marca al menos un dataset.');
      await postJson('/api/process/start', { kind, options });
    } catch (error) {
      const slot = document.querySelector(`[data-process-slot="${kind}"]`);
      slot.innerHTML = `<p class="run-message is-error">${escapeHtml(error.message)}</p>`;
    }
  }

  function setResultsTab(tab) {
    document.querySelectorAll('[data-results-tab]').forEach((el) => {
      const active = el.dataset.resultsTab === tab;
      el.classList.toggle('is-active', active);
      el.setAttribute('aria-selected', String(active));
    });
    document.querySelectorAll('[data-results-panel]').forEach((el) => { el.hidden = el.dataset.resultsPanel !== tab; });
    if (tab === 'compare') loadRunsCatalog();
    else loadExperiments();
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
    if (event.target.name === 'dataset' && LR_RECOMENDADO[event.target.value] !== undefined) {
      setField('lr', LR_RECOMENDADO[event.target.value]);
      if (event.target.value === 'agnews' && Number(form.elements.sim_bw_max.value) <= 10) {
        setField('sim_bw_min', 3);
        setField('sim_bw_max', 300);
      }
    }
    if (event.target.name === 'execution_mode') {
      const presets = event.target.value === 'physical'
        ? { n_clients: 6, rounds: 20 }
        : { n_clients: 10, rounds: 50 };
      setField('n_clients', presets.n_clients);
      setField('rounds', presets.rounds);
    }
    persistAndRender();
  });

  setInterval(refreshPeerNode, 2000);
  document.getElementById('watch-id').addEventListener('change', refreshPeerNode);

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
  document.querySelectorAll('.run-mode-tab').forEach((tab) => {
    tab.addEventListener('click', () => setRunMode(tab.dataset.runMode));
  });
  document.querySelectorAll('[data-preset]').forEach((button) => {
    button.addEventListener('click', () => applyPreset(button.dataset.preset));
  });
  document.querySelectorAll('input[name="watch-role"]').forEach((el) => el.addEventListener('change', () => {
    updateRoleFields();
    loadEnvironment();
  }));
  document.querySelectorAll('[data-results-tab]').forEach((el) => el.addEventListener('click', () => setResultsTab(el.dataset.resultsTab)));
  document.querySelectorAll('[data-experiment]').forEach((el) => el.addEventListener('click', () => startExperiment(el.dataset.experiment)));
  document.getElementById('compare-button').addEventListener('click', runCompare);
  document.getElementById('compare-refresh').addEventListener('click', loadRunsCatalog);
  document.getElementById('grid-select').addEventListener('change', renderGrid);
  datasetChecks('baseline-datasets', ['bank', 'diabetes', 'agnews']);
  datasetChecks('grid-datasets', ['bank']);
  ['net-hetero', 'net-degrade-on', 'net-fail-on', 'watch-ip', 'watch-run', 'watch-id', 'watch-backup-ip', 'watch-myip'].forEach((id) => {
    document.getElementById(id).addEventListener('input', updateRunPanel);
    document.getElementById(id).addEventListener('change', updateRunPanel);
  });
  dropToggle.addEventListener('change', updateDropControls);
  importInput.addEventListener('change', (event) => {
    const [file] = event.target.files;
    if (file) importConfig(file);
  });

  loadSavedConfig();
  updatePreview();
  updateDropControls();
  setRunMode('semi');
  updateRoleFields();
  pollLiveState();
  window.setTimeout(() => setResultsTab('compare'), 800);
})();
