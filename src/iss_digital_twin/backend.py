import asyncio
import math
import webbrowser
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pymap3d as pm
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .alerts import compute_next_eclipse_event, evaluate_operational_alerts
from .channels import ISS_CHANNELS
from .crew_service import CACHE_TTL_SECONDS, CrewState, get_iss_crew
from .physics import (
    R_EARTH_EQ,
    advance_state_vector,
    compute_beta_and_orbital_phase,
    compute_sun_and_eclipse,
    propagate_orbit,
    rk4_step,
)
from .recorder import ParquetRecorder
from .telemetry_core import ISSLiveClientManager, SharedISSState

ROOT_DIR = Path(__file__).resolve().parents[2]
FRONTEND_HTML = ROOT_DIR / "frontend" / "index.html"
CREW_CACHE_PATH = ROOT_DIR / "data" / "iss_crew.json"
PARQUET_DIR = ROOT_DIR / "data" / "parquet"
APP_URL = "http://127.0.0.1:8000"

iss_state = SharedISSState()
_enable_recording: bool = False
_parquet_dir: Path = PARQUET_DIR


def build_payload() -> Dict[str, Any]:
    snap = iss_state.snapshot()
    vals = snap["values"]
    stale_map = snap["stale"]
    signal_aos = snap["signal_aos"]
    link_state = snap["link_state"]
    ls_status = snap["ls_status"]
    state_age_s = snap["state_age_s"]
    iss_gmt_display = snap["iss_gmt_display"]
    crew_state = snap["crew"]

    now = datetime.now(timezone.utc)

    def v(pui: str, default: float = 0.0) -> float:
        val = vals.get(pui)
        return float(val) if val is not None else default

    r_vec = np.array([v("USLAB000032"), v("USLAB000033"), v("USLAB000034")])
    v_vec = np.array([v("USLAB000035"), v("USLAB000036"), v("USLAB000037")])

    if state_age_s > 2.0:
        r_vec, v_vec = advance_state_vector(r_vec, v_vec, state_age_s)

    radius_km = float(np.linalg.norm(r_vec))
    speed_kms = float(np.linalg.norm(v_vec))

    if radius_km > 6000.0:
        lat, lon, alt_m = pm.eci2geodetic(
            r_vec[0] * 1000.0, r_vec[1] * 1000.0, r_vec[2] * 1000.0, now
        )
        lat, lon, alt_km = float(lat), float(lon), float(alt_m) / 1000.0

        past_trail_2d, past_trail_3d = iss_state.record_trail_point(
            now.timestamp(), lat, lon, r_vec
        )

        horizon_angle = math.acos(
            min(1.0, R_EARTH_EQ / (R_EARTH_EQ + max(0.0, alt_km)))
        )
        footprint_radius_m = R_EARTH_EQ * horizon_angle * 1000.0

        nadir_dir = [round(float(x), 5) for x in (-r_vec / radius_km)]
        vel_dir = [round(float(x), 5) for x in (v_vec / max(1e-6, speed_kms))]
    else:
        lat, lon, alt_km, footprint_radius_m = 0.0, 0.0, 0.0, 2200000.0
        past_trail_2d, past_trail_3d = [], []
        nadir_dir = [0.0, -1.0, 0.0]
        vel_dir = [1.0, 0.0, 0.0]

    sun_dir, in_eclipse = compute_sun_and_eclipse(r_vec, now)
    beta_deg, orbital_phase_deg = compute_beta_and_orbital_phase(r_vec, v_vec, sun_dir)
    predicted_segments, predicted_j2000 = propagate_orbit(
        r_vec, v_vec, now, horizon_minutes=95, dt=30.0
    )

    bus_voltages = {
        "1A": vals.get("S4000001"),
        "3A": vals.get("S4000004"),
        "1B": vals.get("S6000001"),
        "3B": vals.get("S6000004"),
        "2A": vals.get("P4000001"),
        "4A": vals.get("P4000004"),
        "2B": vals.get("P6000001"),
        "4B": vals.get("P6000004"),
    }
    valid_volts = [
        val for val in bus_voltages.values() if val is not None and val > 50.0
    ]
    avg_bus_voltage_v = (
        round(sum(valid_volts) / len(valid_volts), 1) if valid_volts else 0.0
    )

    channels_out = {
        pui: {
            "name": meta["name"],
            "unit": meta["unit"],
            "subsystem": meta["subsystem"],
            "value": vals[pui],
            "display": iss_gmt_display if pui == "TIME_000001" else None,
            "stale": stale_map[pui],
        }
        for pui, meta in ISS_CHANNELS.items()
    }

    eclipse_forecast = compute_next_eclipse_event(
        r_km=r_vec,
        v_kms=v_vec,
        now_utc=now,
        in_eclipse_now=in_eclipse,
        step_rk4_fn=rk4_step,
        sun_eclipse_fn=compute_sun_and_eclipse,
    )

    cmg_momentum_nms = vals.get("USLAB000009")
    raw_sat_pct = vals.get("USLAB000010")
    if raw_sat_pct is not None and raw_sat_pct >= 0.0:
        cmg_momentum_pct = round(float(raw_sat_pct), 1)
    elif cmg_momentum_nms is not None and cmg_momentum_nms >= 0.0:
        cmg_momentum_pct = round((float(cmg_momentum_nms) / 19040.0) * 100.0, 1)
    else:
        cmg_momentum_pct = None

    alerts = evaluate_operational_alerts(
        snapshot={
            "link_state": link_state,
            "state_age_s": state_age_s,
            "in_eclipse": in_eclipse,
            "cmg_momentum_pct": cmg_momentum_pct,
        },
        eclipse_forecast=eclipse_forecast,
    )

    return {
        "timestamp_utc": now.isoformat(),
        "signal_aos": signal_aos,
        "link_state": link_state,
        "in_eclipse": in_eclipse,
        "ls_status": ls_status,
        "total_mass_kg": round(v("USLAB000039"), 1),
        "avg_bus_voltage_v": avg_bus_voltage_v,
        "cmg_momentum_pct": cmg_momentum_pct,
        "eclipse_forecast": eclipse_forecast,
        "alerts": alerts,
        "crew": crew_state,
        "timestamp_utc": now.isoformat(),
        "signal_aos": signal_aos,
        "link_state": link_state,
        "in_eclipse": in_eclipse,
        "ls_status": ls_status,
        "total_mass_kg": round(v("USLAB000039"), 1),
        "avg_bus_voltage_v": avg_bus_voltage_v,
        "crew": crew_state,
        "orbit_2d": {
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "altitude_km": round(alt_km, 2),
            "earth_center_dist_km": round(radius_km, 2),
            "velocity_kms": round(speed_kms, 3),
            "footprint_radius_m": round(footprint_radius_m, 0),
            "beta_deg": beta_deg,
            "orbital_phase_deg": orbital_phase_deg,
            "r_j2000_km": [round(float(x), 2) for x in r_vec],
            "v_j2000_kms": [round(float(x), 4) for x in v_vec],
            "past_trail": past_trail_2d,
            "past_trail_j2000": past_trail_3d,
            "predicted_orbit_segments": predicted_segments,
            "predicted_j2000_km": predicted_j2000,
        },
        "attitude_3d": {
            "quaternion_threejs_xyzw": [
                v("USLAB000019"),
                v("USLAB000020"),
                v("USLAB000021"),
                v("USLAB000018", 1.0),
            ],
            "vectors_j2000": {
                "nadir": nadir_dir,
                "velocity": vel_dir,
                "sun": sun_dir,
            },
            "joints_deg": {
                "sarj_starboard": v("S0000003"),
                "sarj_port": v("S0000004"),
                "bga_1a": v("S4000007"),
                "bga_3a": v("S4000008"),
                "bga_1b": v("S6000007"),
                "bga_3b": v("S6000008"),
                "bga_2a": v("P4000007"),
                "bga_4a": v("P4000008"),
                "bga_2b": v("P6000007"),
                "bga_4b": v("P6000008"),
                "trrj_starboard": v("S0000001"),
                "trrj_port": v("S0000002"),
            },
        },
        "bus_voltages_v": bus_voltages,
        "channels": channels_out,
    }


async def _refresh_crew(force_refresh: bool = False) -> CrewState:
    crew = await asyncio.to_thread(
        get_iss_crew,
        cache_path=CREW_CACHE_PATH,
        ttl_seconds=CACHE_TTL_SECONDS,
        force_refresh=force_refresh,
    )
    iss_state.set_crew(crew)
    return crew


async def _crew_refresh_loop() -> None:
    try:
        await _refresh_crew(force_refresh=False)
        while True:
            await asyncio.sleep(CACHE_TTL_SECONDS)
            await _refresh_crew(force_refresh=False)
    except asyncio.CancelledError:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    crew_task = asyncio.create_task(_crew_refresh_loop())

    recorder: Optional[ParquetRecorder] = None
    if _enable_recording:
        recorder = ParquetRecorder(state=iss_state, output_dir=_parquet_dir)
        recorder.start()

    ls_manager = ISSLiveClientManager(state=iss_state)
    ls_manager.start()

    loop = asyncio.get_running_loop()
    loop.call_later(0.8, webbrowser.open, APP_URL)

    try:
        yield
    finally:
        crew_task.cancel()
        await crew_task
        ls_manager.stop()
        if recorder is not None:
            recorder.stop()


app = FastAPI(title="ISS Digital Twin", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def serve_dashboard():
    return FileResponse(FRONTEND_HTML)


@app.get("/catalog")
async def get_catalog():
    catalog = {pui: dict(meta) for pui, meta in ISS_CHANNELS.items()}
    ranges_path = ROOT_DIR / "data" / "parquet_clean" / "nominal_ranges.json"
    if ranges_path.exists():
        import json
        for item in json.loads(ranges_path.read_text(encoding="utf-8")):
            pui = item.get("pui")
            if pui in catalog and item.get("nominal_calibrado"):
                catalog[pui]["nominal"] = f"{item['nominal_calibrado']} (calibrado 24h)"
    return catalog

@app.get("/alerts")
async def get_alerts():
    payload = build_payload()
    return {
        "timestamp_utc": payload["timestamp_utc"],
        "link_state": payload["link_state"],
        "eclipse_forecast": payload["eclipse_forecast"],
        "alerts": payload["alerts"],
    }


@app.get("/crew")
async def get_crew(refresh: bool = False) -> Optional[CrewState]:
    current = iss_state.get_crew()
    if refresh or current is None:
        return await _refresh_crew(force_refresh=refresh)
    return current


@app.websocket("/ws")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(build_payload())
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        pass


def main(enable_recording: bool = False, parquet_dir: Path = PARQUET_DIR) -> None:
    global _enable_recording, _parquet_dir
    _enable_recording = enable_recording
    _parquet_dir = parquet_dir
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()