from datetime import datetime, timezone
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from iss_plant_sim.app import (
    CMG_MAX_NMS,
    ISSPhysicalPlant,
    PlantCommand,
    R_EARTH,
    app,
    is_in_eclipse,
    rk4_step,
    sun_unit_vector,
)


# --- 1. FUNCIONES FÍSICAS PURAS ---

def test_is_in_eclipse_day_vs_night():
    utc = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    s_hat = sun_unit_vector(utc)
    alt_leo = R_EARTH + 420.0

    # En el lado iluminado (misma dirección que el Sol) -> insolación
    r_day = s_hat * alt_leo
    assert is_in_eclipse(r_day, utc) is False

    # Detrás de la Tierra en el cono de sombra -> eclipse
    r_night = -s_hat * alt_leo
    assert is_in_eclipse(r_night, utc) is True


def test_rk4_step_preserves_leo_radius():
    r0 = np.array([R_EARTH + 420.0, 0.0, 0.0])
    v0 = np.array([0.0, 7.66, 0.0])

    r1, v1 = rk4_step(r0, v0, dt=1.0)

    assert np.linalg.norm(r1) == pytest.approx(np.linalg.norm(r0), rel=1e-4)
    assert np.linalg.norm(v1) == pytest.approx(np.linalg.norm(v0), rel=1e-4)


# --- 2. ESTADO Y ACTUADORES DE LA PLANTA ---

def test_plant_step_accumulates_cmg_momentum():
    plant = ISSPhysicalPlant()
    initial_cmg = plant.cmg_momentum_nms

    plant.step(dt=10.0)

    assert plant.cmg_momentum_nms == pytest.approx(initial_cmg + 18.5)


def test_plant_commands_and_clamping():
    plant = ISSPhysicalPlant()

    # Ganancia de radiador acotada al máximo de 2.0
    plant.apply_command(PlantCommand(command="SET_RADIATOR_GAIN", params={"gain": 5.0}))
    assert plant.radiator_gain == 2.0

    # Desaturación de CMG al 10 %
    plant.apply_command(PlantCommand(command="CMG_DESATURATE", params={"target_pct": 10.0}))
    assert plant.cmg_momentum_nms == pytest.approx(CMG_MAX_NMS * 0.10)

    # Impulso tangencial (prograde) aumenta la velocidad orbital
    v_before = np.linalg.norm(plant.v)
    plant.apply_command(PlantCommand(command="ORBIT_REBOOST_DV", params={"dv_t_mps": 2.0}))
    assert np.linalg.norm(plant.v) > v_before


def test_plant_rejects_unknown_command():
    plant = ISSPhysicalPlant()
    with pytest.raises(HTTPException) as exc_info:
        plant.apply_command(PlantCommand(command="ACTIVATE_HYPERDRIVE"))

    assert exc_info.value.status_code == 400


# --- 3. CONTRATO DE ENDPOINTS FASTAPI ---

def test_plant_api_endpoints():
    # El bloque 'with' ejecuta el lifespan (arranca y detiene el ticker de 1 Hz)
    with TestClient(app) as client:
        res_health = client.get("/health")
        assert res_health.status_code == 200
        assert res_health.json()["status"] == "ok"

        res_tel = client.get("/telemetry")
        assert res_tel.status_code == 200
        tel = res_tel.json()
        assert "USLAB000032" in tel["channels"]
        assert "S4000001" in tel["channels"]

        res_cmd = client.post(
            "/command",
            json={"command": "SET_SOLAR_TRACKING", "params": {"mode": "MANUAL"}},
        )
        assert res_cmd.status_code == 200
        body = res_cmd.json()
        assert body["accepted"] is True
        assert body["state"]["actuators"]["solar_tracking_mode"] == "MANUAL"