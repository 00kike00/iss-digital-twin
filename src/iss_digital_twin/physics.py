import math
from datetime import datetime, timedelta
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pymap3d as pm

MU_EARTH = 398600.4418  # km^3 / s^2
R_EARTH_EQ = 6378.137   # km


def compute_sun_and_eclipse(
    r_j2000_km: np.ndarray, dt_utc: datetime
) -> Tuple[List[float], bool]:
    """Calcula el vector unitario hacia el Sol en J2000 y si la ISS está en eclipse terrestre."""
    jd = dt_utc.timestamp() / 86400.0 + 2440587.5
    n = jd - 2451545.0
    mean_lon = math.radians((280.460 + 0.9856474 * n) % 360.0)
    mean_anom = math.radians((357.528 + 0.9856003 * n) % 360.0)
    ecl_lon = (
        mean_lon
        + math.radians(1.915) * math.sin(mean_anom)
        + math.radians(0.020) * math.sin(2.0 * mean_anom)
    )
    obliquity = math.radians(23.439 - 0.0000004 * n)

    sun_dir = np.array(
        [
            math.cos(ecl_lon),
            math.cos(obliquity) * math.sin(ecl_lon),
            math.sin(obliquity) * math.sin(ecl_lon),
        ]
    )
    sun_dir /= np.linalg.norm(sun_dir)

    in_eclipse = False
    if np.linalg.norm(r_j2000_km) > 6000.0:
        proj = float(np.dot(r_j2000_km, sun_dir))
        if proj < 0.0:
            perp_dist = float(np.linalg.norm(r_j2000_km - proj * sun_dir))
            if perp_dist < R_EARTH_EQ:
                in_eclipse = True

    return [round(float(x), 5) for x in sun_dir], in_eclipse


def compute_beta_and_orbital_phase(
    r_j2000_km: np.ndarray,
    v_j2000_kms: np.ndarray,
    sun_dir: Sequence[float],
) -> Tuple[float, float]:
    """Devuelve (ángulo_beta_deg, fase_orbital_deg [0..360) desde mediodía orbital)."""
    h_vec = np.cross(r_j2000_km, v_j2000_kms)
    h_norm = float(np.linalg.norm(h_vec))
    if h_norm < 1e-6 or float(np.linalg.norm(r_j2000_km)) < 6000.0:
        return 0.0, 0.0

    h_hat = h_vec / h_norm
    s_hat = np.asarray(sun_dir, dtype=float)
    s_norm = float(np.linalg.norm(s_hat))
    if s_norm < 1e-8:
        return 0.0, 0.0
    s_hat /= s_norm

    sin_beta = max(-1.0, min(1.0, float(np.dot(h_hat, s_hat))))
    beta_deg = math.degrees(math.asin(sin_beta))

    # Proyección del Sol sobre el plano orbital (0° = mediodía orbital, 180° = medianoche/eclipse)
    s_proj = s_hat - float(np.dot(s_hat, h_hat)) * h_hat
    s_proj_norm = float(np.linalg.norm(s_proj))
    if s_proj_norm < 1e-8:
        return round(beta_deg, 3), 0.0

    e1 = s_proj / s_proj_norm
    e2 = np.cross(h_hat, e1)
    phase_rad = math.atan2(float(np.dot(r_j2000_km, e2)), float(np.dot(r_j2000_km, e1)))
    phase_deg = math.degrees(phase_rad) % 360.0

    return round(beta_deg, 3), round(phase_deg, 3)


def _orbital_accel(r_vec: np.ndarray) -> np.ndarray:
    r = float(np.linalg.norm(r_vec))
    if r < 1000.0:
        return np.zeros(3)
    x, y, z = r_vec
    j2 = 1.08262668e-3
    factor_j2 = 1.5 * j2 * MU_EARTH * (R_EARTH_EQ**2) / (r**5)
    z2_r2 = (z / r) ** 2

    a_grav = -MU_EARTH * r_vec / (r**3)
    a_j2 = factor_j2 * np.array(
        [
            x * (5.0 * z2_r2 - 1.0),
            y * (5.0 * z2_r2 - 1.0),
            z * (5.0 * z2_r2 - 3.0),
        ]
    )
    return a_grav + a_j2


def _rk4_step(
    r: np.ndarray, v: np.ndarray, dt: float
) -> Tuple[np.ndarray, np.ndarray]:
    k1_r, k1_v = v, _orbital_accel(r)
    k2_r, k2_v = v + 0.5 * dt * k1_v, _orbital_accel(r + 0.5 * dt * k1_r)
    k3_r, k3_v = v + 0.5 * dt * k2_v, _orbital_accel(r + 0.5 * dt * k2_r)
    k4_r, k4_v = v + dt * k3_v, _orbital_accel(r + dt * k3_r)
    r_next = r + (dt / 6.0) * (k1_r + 2 * k2_r + 2 * k3_r + k4_r)
    v_next = v + (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
    return r_next, v_next

def rk4_step(
    r: np.ndarray, v: np.ndarray, dt: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Paso público de integración orbital RK4 con perturbación gravitatoria J2."""
    return _rk4_step(r, v, dt)

def advance_state_vector(
    r0: np.ndarray, v0: np.ndarray, elapsed_s: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Propaga el último vector de estado conocido durante cortes de señal (LOS)."""
    if float(np.linalg.norm(r0)) < 6000.0 or elapsed_s <= 0.0:
        return r0, v0
    r, v = r0.copy(), v0.copy()
    remaining = min(elapsed_s, 3600.0)
    while remaining > 0.0:
        dt = min(5.0, remaining)
        r, v = _rk4_step(r, v, dt)
        remaining -= dt
    return r, v


def propagate_orbit(
    r0_km: np.ndarray,
    v0_kms: np.ndarray,
    t0: datetime,
    horizon_minutes: int = 95,
    dt: float = 30.0,
) -> Tuple[List[List[List[float]]], List[List[float]]]:
    """Devuelve (segmentos_geodesicos_2d, puntos_inerciales_j2000_km)."""
    if float(np.linalg.norm(r0_km)) < 6000.0:
        return [], []

    steps = int((horizon_minutes * 60) / dt)
    r = r0_km.copy()
    v = v0_kms.copy()

    segments: List[List[List[float]]] = [[]]
    j2000_points: List[List[float]] = []
    prev_lon = None

    for i in range(steps):
        t_curr = t0 + timedelta(seconds=i * dt)
        lat, lon, _ = pm.eci2geodetic(
            r[0] * 1000.0, r[1] * 1000.0, r[2] * 1000.0, t_curr
        )

        if prev_lon is not None and abs(lon - prev_lon) > 180.0:
            segments.append([])

        segments[-1].append([round(float(lat), 4), round(float(lon), 4)])
        j2000_points.append(
            [round(float(r[0]), 1), round(float(r[1]), 1), round(float(r[2]), 1)]
        )
        prev_lon = lon

        r, v = _rk4_step(r, v, dt)

    return [seg for seg in segments if len(seg) > 1], j2000_points


def propagate_horizons(
    r0_km: np.ndarray,
    v0_kms: np.ndarray,
    t0: datetime,
    horizons_s: Sequence[int] = (60, 300, 900, 2700),
    dt: float = 5.0,
) -> List[Dict[str, Any]]:
    """Propaga a horizontes discretos en segundos para evaluar residuos contra telemetría real."""
    if float(np.linalg.norm(r0_km)) < 6000.0 or not horizons_s:
        return []

    targets = sorted({int(h) for h in horizons_s if h > 0})
    max_h = targets[-1]
    target_set = set(targets)

    r = r0_km.copy()
    v = v0_kms.copy()
    elapsed = 0
    results: List[Dict[str, Any]] = []

    while elapsed < max_h:
        step = min(dt, float(max_h - elapsed))
        r, v = _rk4_step(r, v, step)
        elapsed += int(round(step))

        if elapsed in target_set:
            t_target = t0 + timedelta(seconds=elapsed)
            lat, lon, alt_m = pm.eci2geodetic(
                r[0] * 1000.0, r[1] * 1000.0, r[2] * 1000.0, t_target
            )
            _, pred_eclipse = compute_sun_and_eclipse(r, t_target)
            results.append(
                {
                    "horizon_s": elapsed,
                    "target_utc": t_target,
                    "pred_r_x": float(r[0]),
                    "pred_r_y": float(r[1]),
                    "pred_r_z": float(r[2]),
                    "pred_lat": float(lat),
                    "pred_lon": float(lon),
                    "pred_alt_km": float(alt_m) / 1000.0,
                    "pred_in_eclipse": pred_eclipse,
                }
            )

    return results