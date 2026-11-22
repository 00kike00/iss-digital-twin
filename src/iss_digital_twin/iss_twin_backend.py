import asyncio
import threading
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import numpy as np
import pymap3d as pm
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from lightstreamer.client import LightstreamerClient, Subscription, SubscriptionListener

# Constantes orbitales terrestres (WGS84 / J2000)
MU_EARTH = 398600.4418  # km^3 / s^2
R_EARTH_MEAN = 6371.0   # km

TRACKED_PUIS = [
    "TIME_000001",
    "USLAB000032", "USLAB000033", "USLAB000034",  # X, Y, Z (km)
    "USLAB000035", "USLAB000036", "USLAB000037",  # Vx, Vy, Vz (km/s)
    "USLAB000018", "USLAB000019", "USLAB000020", "USLAB000021",  # Q0..Q3
    "USLAB000029",  # CMG Momentum %
    "USLAB000053",  # Presión cabina
    "S0000003", "S0000004",  # SARJ Starboard / Port
    "S4000007", "S4000008", "S6000007", "S6000008",  # BGA Starboard
    "P4000007", "P4000008", "P6000007", "P6000008",  # BGA Port
]


class SharedISSState:
    """Almacén thread-safe entre el hilo de Lightstreamer y el bucle async de FastAPI."""

    def __init__(self):
        self._lock = threading.Lock()
        self.raw: Dict[str, float] = {
            "USLAB000032": 0.0, "USLAB000033": 0.0, "USLAB000034": 0.0,
            "USLAB000035": 0.0, "USLAB000036": 0.0, "USLAB000037": 0.0,
            "USLAB000018": 1.0, "USLAB000019": 0.0, "USLAB000020": 0.0, "USLAB000021": 0.0,
            "USLAB000029": 0.0, "USLAB000053": 0.0,
            "S0000003": 0.0, "S0000004": 0.0,
            "S4000007": 0.0, "S4000008": 0.0, "S6000007": 0.0, "S6000008": 0.0,
            "P4000007": 0.0, "P4000008": 0.0, "P6000007": 0.0, "P6000008": 0.0,
        }
        self.signal_aos: bool = False
        self.last_update_utc: str = ""
        # Estela histórica (últimos ~45 minutos a 1 punto cada 10s = 270 puntos)
        self.past_trail: deque = deque(maxlen=270)
        self._last_trail_ts: float = 0.0

    def update(self, pui: str, value: str, status_class: str):
        with self._lock:
            if pui == "TIME_000001":
                self.signal_aos = status_class != "24"
            elif value is not None:
                try:
                    self.raw[pui] = float(value)
                    if status_class != "24":
                        self.signal_aos = True
                except ValueError:
                    pass
            self.last_update_utc = datetime.now(timezone.utc).isoformat()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "raw": dict(self.raw),
                "signal_aos": self.signal_aos,
                "last_update_utc": self.last_update_utc,
            }


iss_state = SharedISSState()


class TwinLightstreamerListener(SubscriptionListener):
    def onItemUpdate(self, item_update):
        iss_state.update(
            pui=item_update.getItemName(),
            value=item_update.getValue("Value"),
            status_class=item_update.getValue("Status.Class"),
        )


def _orbital_accel(r_vec: np.ndarray) -> np.ndarray:
    """Aceleración gravitatoria kepleriana + perturbación J2."""
    r = np.linalg.norm(r_vec)
    if r < 1000.0:
        return np.zeros(3)
    x, y, z = r_vec
    j2 = 1.08262668e-3
    r_eq = 6378.137
    factor_j2 = 1.5 * j2 * MU_EARTH * (r_eq ** 2) / (r ** 5)
    z2_r2 = (z / r) ** 2

    a_grav = -MU_EARTH * r_vec / (r ** 3)
    a_j2 = factor_j2 * np.array([
        x * (5.0 * z2_r2 - 1.0),
        y * (5.0 * z2_r2 - 1.0),
        z * (5.0 * z2_r2 - 3.0),
    ])
    return a_grav + a_j2


def propagate_orbit_2d(
    r0_km: np.ndarray,
    v0_kms: np.ndarray,
    t0: datetime,
    horizon_minutes: int = 95,
    dt: float = 30.0,
) -> List[List[List[float]]]:
    """
    Propaga la trayectoria con RK4 y devuelve segmentos [[lat, lon], ...]
    divididos al cruzar el antimeridiano (+180 / -180 deg).
    """
    if np.linalg.norm(r0_km) < 6000.0:
        return []

    steps = int((horizon_minutes * 60) / dt)
    r = r0_km.copy()
    v = v0_kms.copy()

    segments: List[List[List[float]]] = [[]]
    prev_lon = None

    for i in range(steps):
        t_curr = t0 + timedelta(seconds=i * dt)
        # pymap3d espera coordenadas en METROS
        lat, lon, _ = pm.eci2geodetic(r[0] * 1000.0, r[1] * 1000.0, r[2] * 1000.0, t_curr)

        # Detectar salto de antimeridiano para no cruzar el mapa con una línea horizontal
        if prev_lon is not None and abs(lon - prev_lon) > 180.0:
            segments.append([])

        segments[-1].append([round(float(lat), 4), round(float(lon), 4)])
        prev_lon = lon

        # Paso RK4
        k1_r, k1_v = v, _orbital_accel(r)
        k2_r, k2_v = v + 0.5 * dt * k1_v, _orbital_accel(r + 0.5 * dt * k1_r)
        k3_r, k3_v = v + 0.5 * dt * k2_v, _orbital_accel(r + 0.5 * dt * k2_r)
        k4_r, k4_v = v + dt * k3_v, _orbital_accel(r + dt * k3_r)

        r = r + (dt / 6.0) * (k1_r + 2 * k2_r + 2 * k3_r + k4_r)
        v = v + (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)

    return [seg for seg in segments if len(seg) > 1]


def build_twin_payload() -> Dict[str, Any]:
    snap = iss_state.snapshot()
    raw = snap["raw"]
    now = datetime.now(timezone.utc)

    r_vec = np.array([raw["USLAB000032"], raw["USLAB000033"], raw["USLAB000034"]])
    v_vec = np.array([raw["USLAB000035"], raw["USLAB000036"], raw["USLAB000037"]])

    radius_km = float(np.linalg.norm(r_vec))
    speed_kms = float(np.linalg.norm(v_vec))

    if radius_km > 6000.0:
        lat, lon, alt_m = pm.eci2geodetic(
            r_vec[0] * 1000.0, r_vec[1] * 1000.0, r_vec[2] * 1000.0, now
        )
        lat, lon, alt_km = float(lat), float(lon), float(alt_m) / 1000.0

        # Guardar punto en la estela histórica cada 10 segundos
        now_ts = now.timestamp()
        if now_ts - iss_state._last_trail_ts >= 10.0:
            iss_state.past_trail.append([round(lat, 4), round(lon, 4)])
            iss_state._last_trail_ts = now_ts
    else:
        lat, lon, alt_km = 0.0, 0.0, 0.0

    predicted_segments = propagate_orbit_2d(r_vec, v_vec, now, horizon_minutes=95, dt=30.0)

    return {
        "timestamp_utc": now.isoformat(),
        "signal_aos": snap["signal_aos"],
        # Datos para la vista 2D (Mapa Tierra + Trayectoria)
        "orbit_2d": {
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "altitude_km": round(alt_km, 2),
            "earth_center_dist_km": round(radius_km, 2),
            "velocity_kms": round(speed_kms, 3),
            "past_trail": list(iss_state.past_trail),
            "predicted_orbit_segments": predicted_segments,
        },
        # Datos para la vista 3D aislada (Modelo ISS + Actitud + Paneles)
        "attitude_3d": {
            # Orden estándar (w, x, y, z) y adaptado a Three.js (x, y, z, w)
            "quaternion_wxyz": [
                raw["USLAB000018"], raw["USLAB000019"], raw["USLAB000020"], raw["USLAB000021"]
            ],
            "quaternion_threejs_xyzw": [
                raw["USLAB000019"], raw["USLAB000020"], raw["USLAB000021"], raw["USLAB000018"]
            ],
            "solar_arrays_deg": {
                "sarj_starboard": raw["S0000003"],
                "sarj_port": raw["S0000004"],
                "bga_1a": raw["S4000007"],
                "bga_3a": raw["S4000008"],
                "bga_1b": raw["S6000007"],
                "bga_3b": raw["S6000008"],
                "bga_2a": raw["P4000007"],
                "bga_4a": raw["P4000008"],
                "bga_2b": raw["P6000007"],
                "bga_4b": raw["P6000008"],
            },
        },
        # Subsistemas para el Monitor de Salud (Chronos / MOMENT)
        "health": {
            "cmg_momentum_pct": raw["USLAB000029"],
            "cabin_pressure_mmhg": raw["USLAB000053"],
        },
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    ls_client = LightstreamerClient("https://push.lightstreamer.com", "ISSLIVE")
    sub = Subscription(
        mode="MERGE",
        items=TRACKED_PUIS,
        fields=["Value", "TimeStamp", "Status.Class"],
    )
    sub.addListener(TwinLightstreamerListener())
    ls_client.subscribe(sub)
    ls_client.connect()
    yield
    ls_client.unsubscribe(sub)
    ls_client.disconnect()


app = FastAPI(title="ISS Digital Twin Backend", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/state")
async def get_current_state():
    """Endpoint REST para inspección rápida en el navegador."""
    return build_twin_payload()


@app.websocket("/ws")
async def websocket_telemetry(websocket: WebSocket):
    """Stream en tiempo real a 1 Hz para alimentar las vistas 2D y 3D."""
    await websocket.accept()
    try:
        while True:
            payload = build_twin_payload()
            await websocket.send_json(payload)
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)