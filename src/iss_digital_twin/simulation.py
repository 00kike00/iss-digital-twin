from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np
from pydantic import BaseModel, Field

from iss_plant_sim.app import CMG_MAX_NMS, MU_EARTH, R_EARTH, is_in_eclipse, rk4_step


class WhatIfRequest(BaseModel):
    horizon_min: int = Field(default=90, ge=5, le=240, description="Horizonte de simulación en minutos")
    step_s: int = Field(default=30, ge=5, le=120, description="Paso de muestreo de salida en segundos")
    # Escenario orbital: impulso Delta-V en marco local LVLH/RTN (m/s)
    dv_r_mps: float = Field(default=0.0, ge=-25.0, le=25.0)
    dv_t_mps: float = Field(default=0.0, ge=-25.0, le=25.0)
    dv_n_mps: float = Field(default=0.0, ge=-25.0, le=25.0)
    # Escenario subsistemas: par perturbador extra y deriva térmica
    cmg_torque_multiplier: float = Field(default=1.0, ge=0.0, le=10.0)
    cabin_heat_offset_c: float = Field(default=0.0, ge=-5.0, le=15.0)
    # Opcional: estado inicial explícito (si se omite, toma el estado vivo del gemelo)
    r0_km: list[float] | None = None
    v0_kms: list[float] | None = None
    cmg_momentum_nms: float | None = None
    cabin_temp_c: float | None = None


class ActuationRequest(BaseModel):
    command: str = Field(..., description="SET_SOLAR_TRACKING | SET_RADIATOR_GAIN | CMG_DESATURATE | ORBIT_REBOOST_DV")
    params: dict[str, Any] = Field(default_factory=dict)
    approved_by: str | None = Field(
        default=None,
        description="Identificador del operador humano que autoriza comandos de riesgo moderado/crítico",
    )
    reason: str = Field(default="Optimización operativa desde Gemelo Digital")


def orbital_elements_summary(r: np.ndarray, v: np.ndarray) -> dict[str, float]:
    r_norm = float(np.linalg.norm(r))
    v_norm = float(np.linalg.norm(v))
    energy = 0.5 * (v_norm ** 2) - MU_EARTH / r_norm
    sma_km = -MU_EARTH / (2.0 * energy)
    h_vec = np.cross(r, v)
    ecc_vec = (np.cross(v, h_vec) / MU_EARTH) - (r / r_norm)
    ecc = float(np.linalg.norm(ecc_vec))
    perigee_alt = sma_km * (1.0 - ecc) - R_EARTH
    apogee_alt = sma_km * (1.0 + ecc) - R_EARTH
    period_min = (2.0 * math.pi * math.sqrt((sma_km ** 3) / MU_EARTH)) / 60.0
    return {
        "altitude_km": round(r_norm - R_EARTH, 3),
        "semi_major_axis_km": round(sma_km, 3),
        "eccentricity": round(ecc, 6),
        "perigee_alt_km": round(perigee_alt, 3),
        "apogee_alt_km": round(apogee_alt, 3),
        "period_min": round(period_min, 3),
    }


def rtn_to_eci_dv(r: np.ndarray, v: np.ndarray, dv_r: float, dv_t: float, dv_n: float) -> np.ndarray:
    r_hat = r / np.linalg.norm(r)
    n_vec = np.cross(r, v)
    n_hat = n_vec / np.linalg.norm(n_vec)
    t_hat = np.cross(n_hat, r_hat)
    return (dv_r * r_hat + dv_t * t_hat + dv_n * n_hat) / 1000.0


def run_what_if_simulation(
    req: WhatIfRequest,
    live_r: np.ndarray,
    live_v: np.ndarray,
    live_utc: datetime,
    live_cmg_nms: float = 3400.0,
    live_temp_c: float = 23.45,
) -> dict[str, Any]:
    """Ejecuta una simulación contrafactual aislada (Nivel 4) sin mutar el estado vivo."""
    r_base = np.array(req.r0_km, dtype=float) if req.r0_km is not None else live_r.copy()
    v_base = np.array(req.v0_kms, dtype=float) if req.v0_kms is not None else live_v.copy()

    dv_eci = rtn_to_eci_dv(r_base, v_base, req.dv_r_mps, req.dv_t_mps, req.dv_n_mps)
    r_sim = r_base.copy()
    v_sim = v_base + dv_eci

    cmg_start = req.cmg_momentum_nms if req.cmg_momentum_nms is not None else live_cmg_nms
    temp_start = req.cabin_temp_c if req.cabin_temp_c is not None else live_temp_c

    total_s = req.horizon_min * 60
    dt_int = 10.0  # Paso interno de integración física (10 s)
    t_elapsed = 0.0
    t0_ts = live_utc.timestamp()

    cmg_val = float(cmg_start)
    temp_val = float(temp_start)
    time_to_cmg_80_min: float | None = None
    time_to_temp_27_min: float | None = None

    eclipse_base_s = 0.0
    eclipse_sim_s = 0.0
    trajectory: list[dict[str, Any]] = []

    while t_elapsed <= total_s:
        cur_utc = datetime.fromtimestamp(t0_ts + t_elapsed, tz=timezone.utc)
        ecl_b = is_in_eclipse(r_base, cur_utc)
        ecl_s = is_in_eclipse(r_sim, cur_utc)
        if ecl_b:
            eclipse_base_s += dt_int
        if ecl_s:
            eclipse_sim_s += dt_int

        # Proyección física de subsistemas bajo el escenario What-If
        cmg_val = min(CMG_MAX_NMS, cmg_val + 1.85 * req.cmg_torque_multiplier * dt_int)
        cmg_pct = (cmg_val / CMG_MAX_NMS) * 100.0
        if time_to_cmg_80_min is None and cmg_pct >= 80.0:
            time_to_cmg_80_min = round(t_elapsed / 60.0, 2)

        target_t = (23.1 if ecl_s else 24.3) + req.cabin_heat_offset_c
        temp_val += (target_t - temp_val) * 0.02 * dt_int
        if time_to_temp_27_min is None and temp_val >= 27.0:
            time_to_temp_27_min = round(t_elapsed / 60.0, 2)

        if int(round(t_elapsed)) % req.step_s == 0:
            alt_b = float(np.linalg.norm(r_base)) - R_EARTH
            alt_s = float(np.linalg.norm(r_sim)) - R_EARTH
            sep_km = float(np.linalg.norm(r_sim - r_base))
            trajectory.append({
                "t_min": round(t_elapsed / 60.0, 2),
                "utc": cur_utc.isoformat(),
                "baseline_alt_km": round(alt_b, 3),
                "scenario_alt_km": round(alt_s, 3),
                "delta_alt_km": round(alt_s - alt_b, 3),
                "separation_km": round(sep_km, 3),
                "baseline_eclipse": ecl_b,
                "scenario_eclipse": ecl_s,
                "cmg_saturation_pct": round(cmg_pct, 2),
                "cabin_temp_c": round(temp_val, 2),
            })

        r_base, v_base = rk4_step(r_base, v_base, dt_int)
        r_sim, v_sim = rk4_step(r_sim, v_sim, dt_int)
        t_elapsed += dt_int

    elem_before = orbital_elements_summary(
        np.array(req.r0_km, dtype=float) if req.r0_km is not None else live_r,
        np.array(req.v0_kms, dtype=float) if req.v0_kms is not None else live_v,
    )
    elem_after = orbital_elements_summary(
        np.array(req.r0_km, dtype=float) if req.r0_km is not None else live_r,
        (np.array(req.v0_kms, dtype=float) if req.v0_kms is not None else live_v) + dv_eci,
    )

    return {
        "mode": "what_if_isolated",
        "mutated_live_state": False,
        "inputs": req.model_dump(),
        "orbital_comparison": {
            "baseline": elem_before,
            "scenario": elem_after,
            "delta_sma_km": round(elem_after["semi_major_axis_km"] - elem_before["semi_major_axis_km"], 3),
            "delta_perigee_km": round(elem_after["perigee_alt_km"] - elem_before["perigee_alt_km"], 3),
            "delta_apogee_km": round(elem_after["apogee_alt_km"] - elem_before["apogee_alt_km"], 3),
            "delta_period_min": round(elem_after["period_min"] - elem_before["period_min"], 3),
            "baseline_eclipse_min": round(eclipse_base_s / 60.0, 2),
            "scenario_eclipse_min": round(eclipse_sim_s / 60.0, 2),
        },
        "subsystem_risk_projection": {
            "final_cmg_saturation_pct": trajectory[-1]["cmg_saturation_pct"],
            "time_to_cmg_80pct_min": time_to_cmg_80_min,
            "final_cabin_temp_c": trajectory[-1]["cabin_temp_c"],
            "time_to_temp_27c_min": time_to_temp_27_min,
        },
        "trajectory": trajectory,
    }


class ActuationGovernance:
    """Control de seguridad y auditoría para el flujo bidireccional U_t."""

    RISK_TIERS: dict[str, str] = {
        "SET_SOLAR_TRACKING": "LOW_RISK",       # Actuación automática permitida
        "SET_RADIATOR_GAIN": "LOW_RISK",        # Actuación automática permitida
        "CMG_DESATURATE": "MODERATE_RISK",      # Requiere aprobación humana
        "ORBIT_REBOOST_DV": "CRITICAL_RISK",    # Requiere aprobación humana + límite Delta-V
    }

    def __init__(self, plant_url: str = "http://localhost:8001") -> None:
        self.plant_url = plant_url.rstrip("/")
        self.audit_log: list[dict[str, Any]] = []

    def validate_policy(self, req: ActuationRequest) -> tuple[bool, str, str]:
        cmd = req.command.upper()
        tier = self.RISK_TIERS.get(cmd)
        if tier is None:
            return False, "UNKNOWN", f"Comando '{cmd}' no registrado en la matriz de gobernanza."

        if tier in ("MODERATE_RISK", "CRITICAL_RISK") and not req.approved_by:
            return (
                False,
                tier,
                f"Bloqueado por gobernanza ({tier}): '{cmd}' requiere confirmación humana ('approved_by').",
            )

        if cmd == "ORBIT_REBOOST_DV":
            dv_mag = math.sqrt(
                float(req.params.get("dv_r_mps", 0.0)) ** 2
                + float(req.params.get("dv_t_mps", 0.0)) ** 2
                + float(req.params.get("dv_n_mps", 0.0)) ** 2
            )
            if dv_mag > 5.0:
                return False, tier, f"Bloqueado por envolvente de seguridad: |Δv|={dv_mag:.2f} m/s supera el límite de 5.0 m/s."

        return True, tier, "Autorizado"

    async def dispatch(self, req: ActuationRequest) -> dict[str, Any]:
        allowed, tier, msg = self.validate_policy(req)
        entry: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "command": req.command.upper(),
            "params": req.params,
            "risk_tier": tier,
            "approved_by": req.approved_by or "AUTO_POLICY",
            "reason": req.reason,
            "status": "APPROVED" if allowed else "BLOCKED_BY_GOVERNANCE",
            "detail": msg,
        }
        if not allowed:
            self.audit_log.append(entry)
            return entry

        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{self.plant_url}/command",
                json={
                    "command": req.command.upper(),
                    "params": req.params,
                    "issued_by": f"iss-digital-twin ({entry['approved_by']})",
                },
            )
            resp.raise_for_status()
            plant_res = resp.json()

        entry["status"] = "EXECUTED"
        entry["plant_receipt"] = plant_res.get("receipt")
        self.audit_log.append(entry)
        return entry