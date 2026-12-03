from __future__ import annotations

import asyncio
import math
import os
import random
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MU_EARTH = 398600.4418  # km^3 / s^2
R_EARTH = 6378.137      # km
J2 = 1.08262668e-3
CMG_MAX_NMS = 26475.0   # Capacidad nominal 4 CMGs (~100 % saturación)


def sun_unit_vector(utc: datetime) -> np.ndarray:
    """Vector unitario geocéntrico hacia el Sol en J2000."""
    jd = utc.timestamp() / 86400.0 + 2440587.5
    n = jd - 2451545.0
    L = math.radians((280.460 + 0.9856474 * n) % 360.0)
    g = math.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = L + math.radians(1.915) * math.sin(g) + math.radians(0.020) * math.sin(2.0 * g)
    eps = math.radians(23.4393 - 0.0000004 * n)
    return np.array([
        math.cos(lam),
        math.cos(eps) * math.sin(lam),
        math.sin(eps) * math.sin(lam),
    ], dtype=float)


def is_in_eclipse(r_eci: np.ndarray, utc: datetime) -> bool:
    s_hat = sun_unit_vector(utc)
    proj = float(np.dot(r_eci, s_hat))
    if proj >= 0.0:
        return False
    perp = np.linalg.norm(r_eci - proj * s_hat)
    return bool(perp < R_EARTH)


def accel_j2(r: np.ndarray) -> np.ndarray:
    r_norm = float(np.linalg.norm(r))
    x, y, z = r
    z2 = z * z
    r2 = r_norm * r_norm
    factor = 1.5 * J2 * MU_EARTH * (R_EARTH ** 2) / (r_norm ** 5)
    c_xy = factor * (5.0 * z2 / r2 - 1.0)
    c_z = factor * (5.0 * z2 / r2 - 3.0)
    base = -MU_EARTH / (r_norm ** 3)
    return np.array([
        (base + c_xy) * x,
        (base + c_xy) * y,
        (base + c_z) * z,
    ], dtype=float)


def rk4_step(r: np.ndarray, v: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    k1_r, k1_v = v, accel_j2(r)
    k2_r, k2_v = v + 0.5 * dt * k1_v, accel_j2(r + 0.5 * dt * k1_r)
    k3_r, k3_v = v + 0.5 * dt * k2_v, accel_j2(r + 0.5 * dt * k2_r)
    k4_r, k4_v = v + dt * k3_v, accel_j2(r + dt * k3_r)
    r_next = r + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    v_next = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return r_next, v_next


class PlantCommand(BaseModel):
    command: str = Field(..., description="SET_SOLAR_TRACKING | SET_RADIATOR_GAIN | CMG_DESATURATE | ORBIT_REBOOST_DV")
    params: dict[str, Any] = Field(default_factory=dict)
    issued_by: str = "iss-digital-twin"


class ISSPhysicalPlant:
    """Planta física simulada de la ISS con estado acoplado orbital + subsistemas."""

    def __init__(self) -> None:
        self.sim_utc = datetime.now(timezone.utc)
        # Órbita LEO ~420 km inclinación 51.6°
        self.r = np.array([4200.0, -5300.0, 620.0], dtype=float)
        self.v = np.array([4.85, 3.25, 4.92], dtype=float)
        # Estado interno de subsistemas
        self.cmg_momentum_nms = 3400.0
        self.cabin_temp_c = 23.45
        self.cabin_pressure_mmhg = 758.2
        self.bus_voltage_v = 158.4
        self.solar_tracking_mode = "AUTO_SUN"
        self.radiator_gain = 1.0
        self.command_history: list[dict[str, Any]] = []
        self._rng = random.Random(42)

    def step(self, dt: float = 1.0) -> None:
        self.r, self.v = rk4_step(self.r, self.v, dt)
        self.sim_utc = datetime.fromtimestamp(self.sim_utc.timestamp() + dt, tz=timezone.utc)
        eclipse = is_in_eclipse(self.r, self.sim_utc)

        # EPS: voltaje de bus cae suavemente en eclipse (baterías) y sube en insolación
        target_v = 151.6 if eclipse else (160.2 if self.solar_tracking_mode == "AUTO_SUN" else 155.0)
        self.bus_voltage_v += (target_v - self.bus_voltage_v) * 0.08 * dt

        # GNC: acumulación secular de momento angular por par gravitatorio (~1.8 N·m·s / s)
        self.cmg_momentum_nms = min(CMG_MAX_NMS, self.cmg_momentum_nms + 1.85 * dt)

        # TCS: equilibrio térmico cabina según eclipse y ganancia de radiadores
        heat_load = 23.1 if eclipse else 24.3
        target_t = heat_load - 0.55 * (self.radiator_gain - 1.0)
        self.cabin_temp_c += (target_t - self.cabin_temp_c) * 0.02 * dt

    def apply_command(self, cmd: PlantCommand) -> dict[str, Any]:
        name = cmd.command.upper()
        if name == "SET_SOLAR_TRACKING":
            mode = str(cmd.params.get("mode", "AUTO_SUN"))
            self.solar_tracking_mode = mode
            effect = f"Seguimiento solar fijado en {mode}"
        elif name == "SET_RADIATOR_GAIN":
            gain = float(cmd.params.get("gain", 1.25))
            self.radiator_gain = max(0.5, min(2.0, gain))
            effect = f"Ganancia lazo térmico TCS ajustada a {self.radiator_gain:.2f}x"
        elif name == "CMG_DESATURATE":
            target_pct = float(cmd.params.get("target_pct", 10.0))
            self.cmg_momentum_nms = max(500.0, CMG_MAX_NMS * (target_pct / 100.0))
            effect = f"Desaturación CMG ejecutada -> {self.cmg_momentum_nms:.1f} N·m·s ({target_pct:.1f} %)"
        elif name == "ORBIT_REBOOST_DV":
            dv_r = float(cmd.params.get("dv_r_mps", 0.0))
            dv_t = float(cmd.params.get("dv_t_mps", 0.5))
            dv_n = float(cmd.params.get("dv_n_mps", 0.0))
            r_hat = self.r / np.linalg.norm(self.r)
            n_vec = np.cross(self.r, self.v)
            n_hat = n_vec / np.linalg.norm(n_vec)
            t_hat = np.cross(n_hat, r_hat)
            dv_eci_kms = (dv_r * r_hat + dv_t * t_hat + dv_n * n_hat) / 1000.0
            self.v = self.v + dv_eci_kms
            effect = f"Impulso orbital aplicado RTN=({dv_r:+.2f}, {dv_t:+.2f}, {dv_n:+.2f}) m/s"
        else:
            raise HTTPException(status_code=400, detail=f"Comando desconocido en planta: {name}")

        receipt = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "command": name,
            "params": cmd.params,
            "issued_by": cmd.issued_by,
            "effect": effect,
        }
        self.command_history.append(receipt)
        return receipt

    def read_sensors(self) -> dict[str, Any]:
        """Genera observaciones ruidosas O_t en formato PUI compatible con ISSLIVE."""
        n_pos = lambda: self._rng.gauss(0.0, 0.05)
        n_vel = lambda: self._rng.gauss(0.0, 0.0002)
        sat_pct = (self.cmg_momentum_nms / CMG_MAX_NMS) * 100.0
        channels = {
            "USLAB000032": round(float(self.r[0]) + n_pos(), 4),
            "USLAB000033": round(float(self.r[1]) + n_pos(), 4),
            "USLAB000034": round(float(self.r[2]) + n_pos(), 4),
            "USLAB000035": round(float(self.v[0]) + n_vel(), 6),
            "USLAB000036": round(float(self.v[1]) + n_vel(), 6),
            "USLAB000037": round(float(self.v[2]) + n_vel(), 6),
            "USLAB000009": round(self.cmg_momentum_nms + self._rng.gauss(0.0, 8.0), 2),
            "USLAB000010": round(sat_pct + self._rng.gauss(0.0, 0.05), 2),
            "USLAB000058": round(self.cabin_pressure_mmhg + self._rng.gauss(0.0, 0.15), 2),
            "USLAB000059": round(self.cabin_temp_c + self._rng.gauss(0.0, 0.04), 2),
            "S4000001": round(self.bus_voltage_v + self._rng.gauss(0.0, 0.2), 2),
            "P4000001": round(self.bus_voltage_v - 0.15 + self._rng.gauss(0.0, 0.2), 2),
            "S1000001": round(3358.0 * self.radiator_gain + self._rng.gauss(0.0, 4.0), 2),
        }
        return {
            "source": "iss-plant-sim",
            "sim_utc": self.sim_utc.isoformat(),
            "in_eclipse": is_in_eclipse(self.r, self.sim_utc),
            "actuators": {
                "solar_tracking_mode": self.solar_tracking_mode,
                "radiator_gain": self.radiator_gain,
            },
            "channels": channels,
        }


plant = ISSPhysicalPlant()


@asynccontextmanager
async def lifespan(_: FastAPI):
    running = True

    async def ticker() -> None:
        while running:
            plant.step(1.0)
            await asyncio.sleep(1.0)

    task = asyncio.create_task(ticker())
    try:
        yield
    finally:
        running = False
        task.cancel()


app = FastAPI(title="ISS Physical Plant Simulator (HIL/SIL)", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "iss-plant-sim", "sim_utc": plant.sim_utc.isoformat()}


@app.get("/telemetry")
def get_telemetry() -> dict[str, Any]:
    return plant.read_sensors()


@app.post("/command")
def post_command(cmd: PlantCommand) -> dict[str, Any]:
    return {"accepted": True, "receipt": plant.apply_command(cmd), "state": plant.read_sensors()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "iss_plant_sim.app:app",
        host=os.getenv("PLANT_HOST", "0.0.0.0"),
        port=int(os.getenv("PLANT_PORT", "8001")),
    )