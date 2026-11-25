import time
import asyncio
import math
import threading
import webbrowser
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pymap3d as pm
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from lightstreamer.client import LightstreamerClient, Subscription, SubscriptionListener, ClientListener

from .channels import ISS_CHANNELS
from .crew_service import CACHE_TTL_SECONDS, CrewState, get_iss_crew

MU_EARTH = 398600.4418  # km^3 / s^2
R_EARTH_EQ = 6378.137   # km

ROOT_DIR = Path(__file__).resolve().parents[2]
FRONTEND_HTML = ROOT_DIR / "frontend" / "index.html"
CREW_CACHE_PATH = ROOT_DIR / "data" / "iss_crew.json"
APP_URL = "http://127.0.0.1:8000"


class SharedISSState:
    def __init__(self):
        self._lock = threading.Lock()
        self.values: Dict[str, float | None] = {pui: None for pui in ISS_CHANNELS}
        self.stale: Dict[str, bool] = {pui: True for pui in ISS_CHANNELS}
        self.last_aos_ts: float = 0.0
        self.past_trail: deque = deque(maxlen=270)        # [lat, lon]
        self.past_trail_j2000: deque = deque(maxlen=270)  # [x, y, z] km
        self._last_trail_ts: float = 0.0
        self.crew: Optional[CrewState] = None

    def update(self, pui: str, raw_val: str | None, status_class: str | None):
        with self._lock:
            is_stale = status_class == "24"
            self.stale[pui] = is_stale

            # Cualquier canal con dato vivo (Status.Class != "24") confirma enlace AOS
            if not is_stale and raw_val is not None:
                self.last_aos_ts = time.monotonic()

            if raw_val is not None:
                try:
                    val = float(raw_val)
                    if pui in ("USLAB000035", "USLAB000036", "USLAB000037"):
                        val /= 1000.0
                    if pui == "USLAB000010":
                        val *= 1.355818
                    self.values[pui] = val
                except ValueError:
                    pass

    def set_crew(self, crew_state: CrewState) -> None:
        with self._lock:
            self.crew = crew_state

    def snapshot(self) -> Tuple[Dict[str, float | None], Dict[str, bool], bool, Optional[CrewState]]:
        with self._lock:
            is_aos = (time.monotonic() - self.last_aos_ts) < 15.0 if self.last_aos_ts > 0 else False
            return dict(self.values), dict(self.stale), is_aos, self.crew


iss_state = SharedISSState()


class LSConnectionLogger(ClientListener):
    def onStatusChange(self, status: str):
        print(f"[ISSLIVE] Conexión: {status}")

    def onServerError(self, code: int, message: str):
        print(f"[ISSLIVE] Error ({code}): {message}")


class TwinListener(SubscriptionListener):
    def onItemUpdate(self, item_update):
        iss_state.update(
            pui=item_update.getItemName(),
            raw_val=item_update.getValue("Value"),
            status_class=item_update.getValue("Status.Class"),
        )

def compute_sun_and_eclipse(r_j2000_km: np.ndarray, dt_utc: datetime) -> Tuple[List[float], bool]:
    """Calcula el vector unitario hacia el Sol en J2000 y si la ISS está en eclipse terrestre."""
    jd = dt_utc.timestamp() / 86400.0 + 2440587.5
    n = jd - 2451545.0
    mean_lon = math.radians((280.460 + 0.9856474 * n) % 360.0)
    mean_anom = math.radians((357.528 + 0.9856003 * n) % 360.0)
    ecl_lon = mean_lon + math.radians(1.915) * math.sin(mean_anom) + math.radians(0.020) * math.sin(2.0 * mean_anom)
    obliquity = math.radians(23.439 - 0.0000004 * n)

    sun_dir = np.array([
        math.cos(ecl_lon),
        math.cos(obliquity) * math.sin(ecl_lon),
        math.sin(obliquity) * math.sin(ecl_lon),
    ])
    sun_dir /= np.linalg.norm(sun_dir)

    in_eclipse = False
    if np.linalg.norm(r_j2000_km) > 6000.0:
        proj = float(np.dot(r_j2000_km, sun_dir))
        if proj < 0.0:
            perp_dist = float(np.linalg.norm(r_j2000_km - proj * sun_dir))
            if perp_dist < R_EARTH_EQ:
                in_eclipse = True

    return [round(float(x), 5) for x in sun_dir], in_eclipse


def _orbital_accel(r_vec: np.ndarray) -> np.ndarray:
    r = np.linalg.norm(r_vec)
    if r < 1000.0:
        return np.zeros(3)
    x, y, z = r_vec
    j2 = 1.08262668e-3
    factor_j2 = 1.5 * j2 * MU_EARTH * (R_EARTH_EQ ** 2) / (r ** 5)
    z2_r2 = (z / r) ** 2

    a_grav = -MU_EARTH * r_vec / (r ** 3)
    a_j2 = factor_j2 * np.array([
        x * (5.0 * z2_r2 - 1.0),
        y * (5.0 * z2_r2 - 1.0),
        z * (5.0 * z2_r2 - 3.0),
    ])
    return a_grav + a_j2


def propagate_orbit(
    r0_km: np.ndarray,
    v0_kms: np.ndarray,
    t0: datetime,
    horizon_minutes: int = 95,
    dt: float = 30.0,
) -> Tuple[List[List[List[float]]], List[List[float]]]:
    """Devuelve (segmentos_geodesicos_2d, puntos_inerciales_j2000_km)."""
    if np.linalg.norm(r0_km) < 6000.0:
        return [], []

    steps = int((horizon_minutes * 60) / dt)
    r = r0_km.copy()
    v = v0_kms.copy()

    segments: List[List[List[float]]] = [[]]
    j2000_points: List[List[float]] = []
    prev_lon = None

    for i in range(steps):
        t_curr = t0 + timedelta(seconds=i * dt)
        lat, lon, _ = pm.eci2geodetic(r[0] * 1000.0, r[1] * 1000.0, r[2] * 1000.0, t_curr)

        if prev_lon is not None and abs(lon - prev_lon) > 180.0:
            segments.append([])

        segments[-1].append([round(float(lat), 4), round(float(lon), 4)])
        j2000_points.append([round(float(r[0]), 1), round(float(r[1]), 1), round(float(r[2]), 1)])
        prev_lon = lon

        k1_r, k1_v = v, _orbital_accel(r)
        k2_r, k2_v = v + 0.5 * dt * k1_v, _orbital_accel(r + 0.5 * dt * k1_r)
        k3_r, k3_v = v + 0.5 * dt * k2_v, _orbital_accel(r + 0.5 * dt * k2_r)
        k4_r, k4_v = v + dt * k3_v, _orbital_accel(r + dt * k3_r)

        r = r + (dt / 6.0) * (k1_r + 2 * k2_r + 2 * k3_r + k4_r)
        v = v + (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)

    return [seg for seg in segments if len(seg) > 1], j2000_points


def build_payload() -> Dict[str, Any]:
    vals, stale_map, signal_aos, crew_state = iss_state.snapshot()
    now = datetime.now(timezone.utc)

    def v(pui: str, default: float = 0.0) -> float:
        val = vals.get(pui)
        return float(val) if val is not None else default

    r_vec = np.array([v("USLAB000032"), v("USLAB000033"), v("USLAB000034")])
    v_vec = np.array([v("USLAB000035"), v("USLAB000036"), v("USLAB000037")])

    radius_km = float(np.linalg.norm(r_vec))
    speed_kms = float(np.linalg.norm(v_vec))

    if radius_km > 6000.0:
        lat, lon, alt_m = pm.eci2geodetic(
            r_vec[0] * 1000.0, r_vec[1] * 1000.0, r_vec[2] * 1000.0, now
        )
        lat, lon, alt_km = float(lat), float(lon), float(alt_m) / 1000.0

        now_ts = now.timestamp()
        if now_ts - iss_state._last_trail_ts >= 10.0:
            iss_state.past_trail.append([round(lat, 4), round(lon, 4)])
            iss_state.past_trail_j2000.append([
                round(float(r_vec[0]), 1),
                round(float(r_vec[1]), 1),
                round(float(r_vec[2]), 1),
            ])
            iss_state._last_trail_ts = now_ts

        horizon_angle = math.acos(min(1.0, R_EARTH_EQ / (R_EARTH_EQ + max(0.0, alt_km))))
        footprint_radius_m = R_EARTH_EQ * horizon_angle * 1000.0

        nadir_dir = [round(float(x), 5) for x in (-r_vec / radius_km)]
        vel_dir = [round(float(x), 5) for x in (v_vec / max(1e-6, speed_kms))]
    else:
        lat, lon, alt_km, footprint_radius_m = 0.0, 0.0, 0.0, 2200000.0
        nadir_dir = [0.0, -1.0, 0.0]
        vel_dir = [1.0, 0.0, 0.0]

    sun_dir, in_eclipse = compute_sun_and_eclipse(r_vec, now)
    predicted_segments, predicted_j2000 = propagate_orbit(r_vec, v_vec, now, horizon_minutes=95, dt=30.0)

    p_1a = v("S4000001") * v("S4000002")
    p_3a = v("S4000004") * v("S4000005")
    p_2a = v("P4000001") * v("P4000002")
    p_4a = v("P4000004") * v("P4000005")
    total_power_kw = (p_1a + p_3a + p_2a + p_4a) / 1000.0

    channels_out = {
        pui: {
            "name": meta["name"],
            "unit": meta["unit"],
            "subsystem": meta["subsystem"],
            "value": vals[pui],
            "stale": stale_map[pui],
        }
        for pui, meta in ISS_CHANNELS.items()
    }

    return {
        "timestamp_utc": now.isoformat(),
        "signal_aos": signal_aos,
        "in_eclipse": in_eclipse,
        "total_mass_kg": round(v("USLAB000039"), 1),
        "total_power_kw": round(total_power_kw, 2),
        "crew": crew_state,
        "orbit_2d": {
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "altitude_km": round(alt_km, 2),
            "earth_center_dist_km": round(radius_km, 2),
            "velocity_kms": round(speed_kms, 3),
            "footprint_radius_m": round(footprint_radius_m, 0),
            "r_j2000_km": [round(float(x), 2) for x in r_vec],
            "v_j2000_kms": [round(float(x), 4) for x in v_vec],
            "past_trail": list(iss_state.past_trail),
            "past_trail_j2000": list(iss_state.past_trail_j2000),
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
        "power_channels_w": {
            "1A": round(p_1a, 1),
            "3A": round(p_3a, 1),
            "2A": round(p_2a, 1),
            "4A": round(p_4a, 1),
        },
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
        while True:
            await asyncio.sleep(CACHE_TTL_SECONDS)
            await _refresh_crew(force_refresh=False)
    except asyncio.CancelledError:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    await _refresh_crew(force_refresh=False)
    crew_task = asyncio.create_task(_crew_refresh_loop())

    ls_client = LightstreamerClient("https://push.lightstreamer.com", "ISSLIVE")
    ls_client.addListener(LSConnectionLogger())

    sub = Subscription(
        mode="MERGE",
        items=list(ISS_CHANNELS.keys()),
        fields=["Value", "Status.Class"],
    )
    sub.addListener(TwinListener())
    ls_client.subscribe(sub)
    ls_client.connect()

    loop = asyncio.get_running_loop()
    loop.call_later(0.8, webbrowser.open, APP_URL)

    try:
        yield
    finally:
        crew_task.cancel()
        await crew_task
        try:
            ls_client.unsubscribe(sub)
            ls_client.disconnect()
        except Exception:
            pass


app = FastAPI(title="ISS Digital Twin - Fase 1", lifespan=lifespan)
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
    """Devuelve metadatos, rangos nominales y explicaciones de los canales."""
    return ISS_CHANNELS


@app.get("/state")
async def get_state():
    return build_payload()


@app.get("/crew")
async def get_crew(refresh: bool = False) -> Optional[CrewState]:
    if refresh or iss_state.crew is None:
        return await _refresh_crew(force_refresh=refresh)
    return iss_state.crew


@app.websocket("/ws")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(build_payload())
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        pass


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()