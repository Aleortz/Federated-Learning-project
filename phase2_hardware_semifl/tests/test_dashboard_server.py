import pytest

from dashboard.server import RequestError, ensure_reconnect_observable, parse_run_request


def cenfl_request(**overrides):
    config = {
        "dataset": "adult",
        "method": "fedavg",
        "policy": "fixed",
        "execution_mode": "simulation",
        "n_clients": 4,
        "rounds": 4,
        "min_clients": 2,
        "local_epochs": 1,
        "batch_size": 64,
        "lr": 0.1,
        "l2": 1e-4,
        "seed": 42,
        "val_frac": 0.1,
        "test_frac": 0.2,
        "scheme": "iid",
        "alpha": 0.3,
        "min_partition_size": 200,
        "min_js": 0.0,
        "round_timeout": 5.0,
        "connect_timeout": 30.0,
        "round_retries": 1,
        "retry_interval": 0.1,
        "reconnect_interval": 0.5,
        "round_delay": 0.0,
    }
    config.update(overrides)
    return {"config": config}


def test_accepts_cenfl_run_with_simulated_disconnect():
    request = cenfl_request()
    request["drop"] = {"worker": "WORKER_3", "round": 2, "seconds": 1.5}

    run_id, config, drop = parse_run_request(request)

    assert run_id.startswith("dashboard_")
    assert config.scheme == "iid"
    assert config.n_clients == 4
    assert drop[0] == "WORKER_3"
    assert drop[1].modo == "offline"
    assert drop[1].en_ronda == 2
    assert drop[1].segundos == 1.5


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("dataset", "bank", "usa Adult"),
        ("method", "fedprox", "solo implementa FedAvg"),
        ("policy", "bandit", "coordinador fijo"),
        ("execution_mode", "physical", "simulaciones locales"),
    ],
)
def test_rejects_unimplemented_design_options(field, value, message):
    with pytest.raises(RequestError, match=message):
        parse_run_request(cenfl_request(**{field: value}))


def test_rejects_disconnect_for_unconfigured_peer():
    request = cenfl_request()
    request["drop"] = {"worker": "WORKER_5", "round": 2, "seconds": 1}

    with pytest.raises(RequestError, match="no está en esta ejecución"):
        parse_run_request(request)


def test_rejects_disconnect_outside_run_rounds():
    request = cenfl_request()
    request["drop"] = {"worker": "WORKER_1", "round": 5, "seconds": 1}

    with pytest.raises(RequestError, match="dentro de las rondas"):
        parse_run_request(request)


def test_keeps_simulation_open_long_enough_to_observe_reconnection():
    request = cenfl_request()
    request["config"]["rounds"] = 10
    request["drop"] = {"worker": "WORKER_1", "round": 3, "seconds": 2}
    _, config, drop = parse_run_request(request)

    delay = ensure_reconnect_observable(config, drop)

    assert delay > 0
    assert delay == config.round_delay
    assert ensure_reconnect_observable(config, None) == delay
