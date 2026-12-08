from datetime import datetime, timezone
import json
import numpy as np
import pytest
from fastapi.testclient import TestClient

import iss_digital_twin.backend as backend_mod
from iss_digital_twin.alerts import (
    compute_next_eclipse_event,
    evaluate_operational_alerts,
)
from iss_digital_twin.channels import ISS_CHANNELS
from iss_digital_twin.crew_service import get_iss_crew
from iss_digital_twin.physics import (
    R_EARTH_EQ,
    advance_state_vector,
    compute_beta_and_orbital_phase,
    compute_sun_and_eclipse,
    propagate_horizons,
    propagate_orbit,
    rk4_step,
)
from iss_digital_twin.recorder import ParquetRecorder
from iss_digital_twin.simulation import (
    ActuationGovernance,
    ActuationRequest,
    TargetSolverRequest,
    WhatIfRequest,
    run_what_if_simulation,
    solve_target_maneuver,
)
from iss_digital_twin.telemetry_core import SharedISSState, convert_raw_value


# --- 1. MODELO FÍSICO Y PROPAGACIÓN ORBITAL (physics.py) ---

def test_rk4_j2_leo_altitude_stability():
    r0 = np.array([R_EARTH_EQ + 415.0, 0.0, 0.0], dtype=float)
    v0 = np.array([0.0, 7.66, 0.0], dtype=float)
    t0 = datetime(2026, 12, 8, 0, 0, 0, tzinfo=timezone.utc)

    segments, j2000_pts = propagate_orbit(r0, v0, t0, horizon_minutes=90, dt=30.0)

    assert len(segments) >= 1
    assert len(j2000_pts) == 180
    altitudes = [float(np.linalg.norm(pt)) - R_EARTH_EQ for pt in j2000_pts]
    assert all(390.0 <= h <= 440.0 for h in altitudes)


def test_advance_state_vector_and_horizons():
    r0 = np.array([4200.0, -5300.0, 620.0], dtype=float)
    v0 = np.array([4.85, 3.25, 4.92], dtype=float)
    t0 = datetime(2026, 12, 8, 0, 0, 0, tzinfo=timezone.utc)

    r_adv, v_adv = advance_state_vector(r0, v0, elapsed_s=30.0)
    assert np.linalg.norm(r_adv - r0) > 100.0
    assert np.linalg.norm(v_adv) == pytest.approx(np.linalg.norm(v0), rel=1e-2)

    preds = propagate_horizons(r0, v0, t0, horizons_s=(60, 300))
    assert [p["horizon_s"] for p in preds] == [60, 300]
    assert all("pred_alt_km" in p and "pred_in_eclipse" in p for p in preds)


def test_sun_eclipse_and_beta_angle():
    utc = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    sun_dir, _ = compute_sun_and_eclipse(np.array([R_EARTH_EQ + 415.0, 0.0, 0.0]), utc)
    s_hat = np.array(sun_dir, dtype=float)

    _, ecl_day = compute_sun_and_eclipse(s_hat * (R_EARTH_EQ + 415.0), utc)
    _, ecl_night = compute_sun_and_eclipse(-s_hat * (R_EARTH_EQ + 415.0), utc)

    assert ecl_day is False
    assert ecl_night is True

    beta_deg, phase_deg = compute_beta_and_orbital_phase(
        np.array([4200.0, -5300.0, 620.0]),
        np.array([4.85, 3.25, 4.92]),
        sun_dir,
    )
    assert -90.0 <= beta_deg <= 90.0
    assert 0.0 <= phase_deg < 360.0


# --- 2. SIMULACIÓN CONTRAFACTUAL Y TARGET SOLVER (simulation.py) ---

def test_what_if_prograde_burn_raises_orbit():
    r0 = np.array([4200.0, -5300.0, 620.0], dtype=float)
    v0 = np.array([4.85, 3.25, 4.92], dtype=float)
    req = WhatIfRequest(
        horizon_min=90,
        step_s=30,
        dv_r_mps=0.0,
        dv_t_mps=2.0,
        dv_n_mps=0.0,
    )

    res = run_what_if_simulation(
        req=req,
        live_r=r0,
        live_v=v0,
        live_utc=datetime(2026, 12, 8, 0, 0, 0, tzinfo=timezone.utc),
        live_cmg_nms=3400.0,
        live_temp_c=23.5,
        live_mass_kg=450000.0,
    )

    assert res["propulsion_budget"]["propellant_used_kg"] > 0.0
    assert res["orbital_comparison"]["delta_sma_km"] > 2.0
    assert len(res["trajectory"]) > 10


def test_target_solver_delta_sma():
    r0 = np.array([4200.0, -5300.0, 620.0], dtype=float)
    v0 = np.array([4.85, 3.25, 4.92], dtype=float)
    req = TargetSolverRequest(objective_type="DELTA_SMA", target_value=2.5)

    res = solve_target_maneuver(req=req, live_r=r0, live_v=v0, live_mass_kg=450000.0)
    assert res["solved_dv_rtn_mps"]["dv_t_mps"] > 0.5
    assert res["propellant_used_kg"] > 0.0


@pytest.mark.asyncio
async def test_actuation_governance_blocks_unsafe_reboost():
    gov = ActuationGovernance(plant_url="http://127.0.0.1:59999")

    # 1. Sin firma de operador -> bloqueado por gobernanza
    entry_no_auth = await gov.dispatch(
        ActuationRequest(
            command="ORBIT_REBOOST_DV",
            params={"dv_r_mps": 0.0, "dv_t_mps": 1.0, "dv_n_mps": 0.0},
            approved_by=None,
            reason="Test sin firma",
        )
    )
    assert entry_no_auth["status"] == "BLOCKED_BY_GOVERNANCE"

    # 2. Impulso excesivo (> 5.0 m/s) incluso con firma -> bloqueado por gobernanza
    entry_over_limit = await gov.dispatch(
        ActuationRequest(
            command="ORBIT_REBOOST_DV",
            params={"dv_r_mps": 0.0, "dv_t_mps": 7.5, "dv_n_mps": 0.0},
            approved_by="Operador-Test",
            reason="Test exceso delta-v",
        )
    )
    assert entry_over_limit["status"] == "BLOCKED_BY_GOVERNANCE"


# --- 3. ESTADO COMPARTIDO, INYECCIÓN Y CONVERSIÓN (telemetry_core.py) ---

def test_shared_state_overrides_and_conversion():
    assert convert_raw_value("USLAB000059", "23.45") == pytest.approx(23.45)

    state = SharedISSState()
    state.set_overrides(
        enabled=True,
        link_state="NASA_LOS",
        state_age_s=720.0,
        in_eclipse=True,
        channel_values={"USLAB000010": 94.0},
    )
    snap = state.snapshot()

    assert snap["override_active"] is True
    assert snap["link_state"] == "NASA_LOS"
    assert snap["state_age_s"] == pytest.approx(720.0)
    assert snap["override_in_eclipse"] is True
    assert snap["values"]["USLAB000010"] == pytest.approx(94.0)

    state.clear_overrides()
    snap_clean = state.snapshot()
    assert snap_clean["override_active"] is False


# --- 4. MOTOR DE DIAGNÓSTICO Y ALERTAS (alerts.py) ---

def test_alerts_cmg_and_bus_voltage_trigger_critical():
    alerts = evaluate_operational_alerts(
        snapshot={
            "link_state": "AOS",
            "state_age_s": 1.0,
            "in_eclipse": False,
            "cmg_momentum_pct": 94.5,
            "avg_bus_voltage_v": 118.0,
            "cabin_temp_c": 23.0,
            "cabin_pressure_mmhg": 758.0,
        }
    )
    by_code = {a["code"]: a for a in alerts}

    assert "CMG_SATURATION_HIGH" in by_code
    assert by_code["CMG_SATURATION_HIGH"]["severity"] == "CRITICAL"
    assert "BUS_VOLTAGE_LOW" in by_code
    assert by_code["BUS_VOLTAGE_LOW"]["severity"] == "CRITICAL"


def test_alerts_nominal_returns_empty_list():
    alerts = evaluate_operational_alerts(
        snapshot={
            "link_state": "AOS",
            "state_age_s": 0.5,
            "in_eclipse": False,
            "cmg_momentum_pct": 25.0,
            "avg_bus_voltage_v": 156.0,
            "cabin_temp_c": 23.0,
            "cabin_pressure_mmhg": 758.0,
        }
    )
    assert alerts == []


def test_next_eclipse_forecast():
    r0 = np.array([4200.0, -5300.0, 620.0], dtype=float)
    v0 = np.array([4.85, 3.25, 4.92], dtype=float)
    now = datetime(2026, 12, 8, 0, 0, 0, tzinfo=timezone.utc)
    _, in_ecl = compute_sun_and_eclipse(r0, now)

    fc = compute_next_eclipse_event(
        r_km=r0,
        v_kms=v0,
        now_utc=now,
        in_eclipse_now=in_ecl,
        step_rk4_fn=rk4_step,
        sun_eclipse_fn=compute_sun_and_eclipse,
    )
    assert fc["status"] in ("TRANSITION_FOUND", "CONTINUOUS_SUNLIGHT", "CONTINUOUS_ECLIPSE")


# --- 5. CATÁLOGO, TRIPULACIÓN Y GRABACIÓN PARQUET ---

def test_channel_catalog_integrity():
    assert len(ISS_CHANNELS) >= 35
    for pui, meta in ISS_CHANNELS.items():
        assert meta["subsystem"] in {"SYS", "GNC", "EPS", "TCS", "ECLSS"}
        assert meta["name"] and meta["desc"]


def test_crew_service_reads_fresh_cache(tmp_path):
    cache_file = tmp_path / "iss_crew.json"
    sample = {
        "count": 1,
        "expeditions": ["Expedition 74"],
        "crew": [
            {
                "id": 1,
                "name": "Astronauta Prueba",
                "role": "Commander",
                "agency": "ESA",
                "expedition": "Expedition 74",
                "priority": 1,
            }
        ],
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "stale": False,
    }
    cache_file.write_text(json.dumps(sample), encoding="utf-8")

    state = get_iss_crew(cache_path=cache_file, ttl_seconds=3600, force_refresh=False)
    assert state["count"] == 1
    assert state["stale"] is False


def test_parquet_recorder_flush(tmp_path):
    state = SharedISSState()
    rec = ParquetRecorder(state=state, output_dir=tmp_path)
    now = datetime.now(timezone.utc)

    rec.record_telemetry_event(
        recv_utc=now,
        nasa_ts_hours=123.45,
        pui="USLAB000059",
        raw_val="23.4",
        val_converted=23.4,
        status_class="24",
        stale=False,
    )
    rec.record_system_event(utc=now, event_type="TEST_EVENT", detail="ok")
    rec.flush()

    assert rec.total_events_written == 1
    parquet_files = list(tmp_path.rglob("*.parquet"))
    assert len(parquet_files) == 2


# --- 6. INTEGRACIÓN API FASTAPI (backend.py) ---

def test_backend_api_endpoints_isolated(monkeypatch):
    monkeypatch.setattr(backend_mod.webbrowser, "open", lambda *args, **kwargs: True)
    monkeypatch.setattr(backend_mod.ISSLiveClientManager, "start", lambda self: None)
    monkeypatch.setattr(backend_mod.ISSLiveClientManager, "stop", lambda self: None)

    async def fake_refresh_crew(force_refresh: bool = False):
        return {"count": 0, "expeditions": [], "crew": [], "updated_at": "", "stale": False}

    monkeypatch.setattr(backend_mod, "_refresh_crew", fake_refresh_crew)

    with TestClient(backend_mod.app) as client:
        r_cat = client.get("/catalog")
        assert r_cat.status_code == 200
        assert "USLAB000032" in r_cat.json()

        r_alerts = client.get("/alerts")
        assert r_alerts.status_code == 200
        body = r_alerts.json()
        assert "timestamp_utc" in body
        assert "alerts" in body
        assert "event_history" in body

        r_ov = client.post(
            "/telemetry/override",
            json={"enabled": True, "channel_values": {"USLAB000010": 95.0}},
        )
        assert r_ov.status_code == 200
        assert any(a["code"] == "CMG_SATURATION_HIGH" for a in r_ov.json()["alerts"])

        r_clear = client.post("/telemetry/override/clear")
        assert r_clear.status_code == 200
        assert r_clear.json()["overrides"]["enabled"] is False

        r_sim = client.post(
            "/simulate/what-if",
            json={
                "dv_r_mps": 0.0,
                "dv_t_mps": 1.5,
                "dv_n_mps": 0.0,
                "horizon_min": 45,
                "step_s": 30,
            },
        )
        assert r_sim.status_code == 200
        sim_body = r_sim.json()
        assert "trajectory" in sim_body
        assert "orbital_comparison" in sim_body
        assert "propulsion_budget" in sim_body

        r_act = client.post(
            "/actuation/dispatch",
            json={
                "command": "ORBIT_REBOOST_DV",
                "params": {"dv_r_mps": 0.0, "dv_t_mps": 9.0, "dv_n_mps": 0.0},
                "approved_by": "Operador-Test",
                "reason": "Prueba límite gobernanza",
            },
        )
        assert r_act.status_code == 200
        assert r_act.json()["entry"]["status"] == "BLOCKED_BY_GOVERNANCE"