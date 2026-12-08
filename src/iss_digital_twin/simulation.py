from __future__ import annotations

import math
import os
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np
import pymap3d as pm
from pydantic import BaseModel, Field

from iss_plant_sim.app import CMG_MAX_NMS, MU_EARTH, R_EARTH, is_in_eclipse, rk4_step

G0_MPS2 = 9.80665
DEFAULT_ISP_S = 300.0  # Impulso específico típico de propulsores hipergólicos Zvezda/Progress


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


class TargetSolverRequest(BaseModel):
    objective_type: str = Field(
        default="DELTA_SMA",
        description="DELTA_SMA | TARGET_MEAN_ALT | TARGET_PERIGEE | DELTA_INCLINATION",
    )
    target_value: float = Field(..., description="Valor objetivo (km o grados según objective_type)")
    mass_kg: float | None = Field(default=None, gt=1000.0)


class ActuationRequest(BaseModel):
    command: str = Field(..., description="SET_SOLAR_TRACKING | SET_RADIATOR_GAIN | CMG_DESATURATE | ORBIT_REBOOST_DV")
    params: dict[str, Any] = Field(default_factory=dict)
    approved_by: str | None = Field(
        default=None,
        description="Identificador del operador humano que autoriza comandos de riesgo moderado/crítico",
    )
    reason: str = Field(default="Optimización operativa desde Gemelo Digital")


def compute_propellant_kg(dv_mag_mps: float, mass_kg: float, isp_s: float = DEFAULT_ISP_S) -> float:
    """Ecuación del cohete de Tsiolkovsky: Δm = m0 * (1 - exp(-|Δv| / (Isp * g0)))."""
    if dv_mag_mps <= 0.0 or mass_kg <= 0.0:
        return 0.0
    ve_mps = isp_s * G0_MPS2
    return round(mass_kg * (1.0 - math.exp(-dv_mag_mps / ve_mps)), 3)


def orbital_elements_summary(r: np.ndarray, v: np.ndarray) -> dict[str, float]:
    r_norm = float(np.linalg.norm(r))
    v_norm = float(np.linalg.norm(v))
    energy = 0.5 * (v_norm ** 2) - MU_EARTH / r_norm
    sma_km = -MU_EARTH / (2.0 * energy)
    h_vec = np.cross(r, v)
    h_norm = float(np.linalg.norm(h_vec))
    inc_rad = math.acos(max(-1.0, min(1.0, float(h_vec[2]) / max(1e-9, h_norm))))
    ecc_vec = (np.cross(v, h_vec) / MU_EARTH) - (r / r_norm)
    ecc = float(np.linalg.norm(ecc_vec))
    perigee_alt = sma_km * (1.0 - ecc) - R_EARTH
    apogee_alt = sma_km * (1.0 + ecc) - R_EARTH
    period_min = (2.0 * math.pi * math.sqrt((sma_km ** 3) / MU_EARTH)) / 60.0
    return {
        "altitude_km": round(r_norm - R_EARTH, 3),
        "semi_major_axis_km": round(sma_km, 3),
        "eccentricity": round(ecc, 6),
        "inclination_deg": round(math.degrees(inc_rad), 4),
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


def _secant_refine(
    eval_fn,
    guess: float,
    tol: float = 1e-6,
    max_iter: int = 12,
    min_bound: float = -25.0,
    max_bound: float = 25.0,
) -> float:
    """Refinamiento numérico por método de la secante acotado a la envolvente [-25, 25] m/s."""
    x0 = max(min_bound, min(max_bound, guess - 0.05 if abs(guess) < 0.05 else guess * 0.96))
    x1 = max(min_bound, min(max_bound, guess))
    if abs(x1 - x0) < 1e-6:
        x0 = max(min_bound, x1 - 0.05)

    f0 = eval_fn(x0)
    f1 = eval_fn(x1)
    for _ in range(max_iter):
        if abs(f1) <= tol:
            break
        denom = f1 - f0
        if abs(denom) < 1e-12:
            break
        x2 = x1 - f1 * (x1 - x0) / denom
        x2 = max(min_bound, min(max_bound, x2))
        x0, f0 = x1, f1
        x1 = x2
        f1 = eval_fn(x1)
    return float(x1)


def solve_target_maneuver(
    req: TargetSolverRequest,
    live_r: np.ndarray,
    live_v: np.ndarray,
    live_mass_kg: float = 420000.0,
) -> dict[str, Any]:
    """Modo inverso (Target Solver): calcula Δv RTN usando Vis-Viva + refinamiento numérico."""
    r0 = np.array(live_r, dtype=float)
    v0 = np.array(live_v, dtype=float)
    r_norm = float(np.linalg.norm(r0))
    v_norm = float(np.linalg.norm(v0))
    mass_kg = float(req.mass_kg) if req.mass_kg is not None else live_mass_kg

    elem0 = orbital_elements_summary(r0, v0)
    obj = req.objective_type.upper()

    dv_r_mps = 0.0
    dv_t_mps = 0.0
    dv_n_mps = 0.0
    clamped = False
    physics_note = ""

    if obj in ("DELTA_SMA", "TARGET_MEAN_ALT"):
        if obj == "DELTA_SMA":
            target_sma = elem0["semi_major_axis_km"] + req.target_value
            label = f"Δa = {req.target_value:+.2f} km (a_obj = {target_sma:.2f} km)"
        else:
            target_sma = R_EARTH + req.target_value
            label = f"Altitud media objetivo = {req.target_value:.2f} km (a_obj = {target_sma:.2f} km)"

        v_req_sq = MU_EARTH * (2.0 / r_norm - 1.0 / target_sma)
        if v_req_sq <= 0.0:
            raise ValueError("El objetivo orbital supera la energía de escape terrestre.")

        dv_guess = (math.sqrt(v_req_sq) - v_norm) * 1000.0

        def err_sma(dvt: float) -> float:
            v_cand = v0 + rtn_to_eci_dv(r0, v0, 0.0, dvt, 0.0)
            return orbital_elements_summary(r0, v_cand)["semi_major_axis_km"] - target_sma

        dv_t_solved = _secant_refine(err_sma, dv_guess)
        clamped = abs(dv_guess) > 25.0
        dv_t_mps = round(dv_t_solved, 3)
        physics_note = (
            f"Vis-Viva: v_obj = sqrt(μ·(2/r₀ - 1/a_obj)) → Δv_T = {dv_t_mps:+.3f} m/s "
            f"para {label}."
        )
        if clamped:
            physics_note += " (Acotado al límite máximo del simulador ±25.0 m/s)."

    elif obj == "TARGET_PERIGEE":
        cur_alt = elem0["altitude_km"]
        effective_target_hp = min(req.target_value, cur_alt)
        r_p_target = R_EARTH + effective_target_hp
        r_a_cur = R_EARTH + elem0["apogee_alt_km"]
        a_hohmann = 0.5 * (r_a_cur + r_p_target)
        v_req_sq = MU_EARTH * (2.0 / r_norm - 1.0 / a_hohmann)
        dv_guess = (math.sqrt(max(1e-6, v_req_sq)) - v_norm) * 1000.0

        def err_perigee(dvt: float) -> float:
            v_cand = v0 + rtn_to_eci_dv(r0, v0, 0.0, dvt, 0.0)
            return orbital_elements_summary(r0, v_cand)["perigee_alt_km"] - effective_target_hp

        dv_t_solved = _secant_refine(err_perigee, dv_guess)
        clamped = abs(dv_guess) > 25.0
        dv_t_mps = round(dv_t_solved, 3)
        if req.target_value > cur_alt:
            physics_note = (
                f"Restricción Kepleriana: un encendido tangencial en t=0 (h₀={cur_alt:.2f} km) no puede situar "
                f"el perigeo por encima de h₀; resuelto para h_p={effective_target_hp:.2f} km (Δv_T={dv_t_mps:+.3f} m/s)."
            )
        else:
            physics_note = (
                f"Transferencia cotangencial: Δv_T = {dv_t_mps:+.3f} m/s ajusta el perigeo a {effective_target_hp:.2f} km."
            )

    elif obj == "DELTA_INCLINATION":
        target_inc = elem0["inclination_deg"] + req.target_value
        dv_guess = 2.0 * v_norm * math.sin(math.radians(req.target_value) / 2.0) * 1000.0

        # Verificar eficiencia nodal local (sensibilidad ∂i / ∂Δv_N)
        inc_plus = orbital_elements_summary(r0, v0 + rtn_to_eci_dv(r0, v0, 0.0, 0.0, 1.0))["inclination_deg"]
        inc_minus = orbital_elements_summary(r0, v0 + rtn_to_eci_dv(r0, v0, 0.0, 0.0, -1.0))["inclination_deg"]
        local_gain_deg_per_mps = abs(inc_plus - inc_minus) / 2.0
        ideal_gain_deg_per_mps = math.degrees(1.0 / (v_norm * 1000.0))
        nodal_efficiency = min(1.0, local_gain_deg_per_mps / max(1e-9, ideal_gain_deg_per_mps))

        if nodal_efficiency < 0.15:
            dv_n_mps = round(max(-25.0, min(25.0, dv_guess)), 3)
            clamped = True
            physics_note = (
                f"Eficiencia nodal baja ({nodal_efficiency * 100:.0f}%): la ISS está cerca del vértice latitudinal "
                f"(donde Δv_N rota el nodo Ω en lugar de i). Espera al cruce ecuatorial para aplicar Δv_N ≈ {dv_guess:+.2f} m/s."
            )
        else:
            adjusted_guess = dv_guess / max(0.15, nodal_efficiency)
            if (inc_plus - elem0["inclination_deg"]) * req.target_value < 0:
                adjusted_guess = -adjusted_guess

            def err_inc(dvn: float) -> float:
                v_cand = v0 + rtn_to_eci_dv(r0, v0, 0.0, 0.0, dvn)
                return orbital_elements_summary(r0, v_cand)["inclination_deg"] - target_inc

            dv_n_solved = _secant_refine(err_inc, adjusted_guess)
            clamped = abs(adjusted_guess) > 25.0
            dv_n_mps = round(dv_n_solved, 3)
            physics_note = (
                f"Maniobra fuera de plano: Δv_N = {dv_n_mps:+.3f} m/s (eficiencia nodal {nodal_efficiency * 100:.0f}%) "
                f"para Δi = {req.target_value:+.4f}°."
            )
    else:
        raise ValueError(f"Objetivo orbital desconocido: '{req.objective_type}'.")

    dv_eci = rtn_to_eci_dv(r0, v0, dv_r_mps, dv_t_mps, dv_n_mps)
    elem_after = orbital_elements_summary(r0, v0 + dv_eci)
    dv_mag = math.sqrt(dv_r_mps ** 2 + dv_t_mps ** 2 + dv_n_mps ** 2)
    propellant_kg = compute_propellant_kg(dv_mag, mass_kg)

    return {
        "objective_type": obj,
        "target_value": req.target_value,
        "solved_dv_rtn_mps": {
            "dv_r_mps": dv_r_mps,
            "dv_t_mps": dv_t_mps,
            "dv_n_mps": dv_n_mps,
            "dv_magnitude_mps": round(dv_mag, 3),
        },
        "propellant_used_kg": propellant_kg,
        "isp_s": DEFAULT_ISP_S,
        "clamped_to_envelope": clamped,
        "exceeds_hil_limit_5mps": dv_mag > 5.0,
        "physics_note": physics_note,
        "predicted_elements": elem_after,
    }


def run_what_if_simulation(
    req: WhatIfRequest,
    live_r: np.ndarray,
    live_v: np.ndarray,
    live_utc: datetime,
    live_cmg_nms: float = 3400.0,
    live_temp_c: float = 23.45,
    live_mass_kg: float = 420000.0,
) -> dict[str, Any]:
    """Ejecuta una simulación contrafactual aislada (Nivel 4) sin mutar el estado vivo."""
    r_base = np.array(req.r0_km, dtype=float) if req.r0_km is not None else live_r.copy()
    v_base = np.array(req.v0_kms, dtype=float) if req.v0_kms is not None else live_v.copy()

    dv_eci = rtn_to_eci_dv(r_base, v_base, req.dv_r_mps, req.dv_t_mps, req.dv_n_mps)
    r_sim = r_base.copy()
    v_sim = v_base + dv_eci

    dv_mag_mps = math.sqrt(req.dv_r_mps ** 2 + req.dv_t_mps ** 2 + req.dv_n_mps ** 2)
    propellant_kg = compute_propellant_kg(dv_mag_mps, live_mass_kg)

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
            lat_s, lon_s, _ = pm.eci2geodetic(
                r_sim[0] * 1000.0, r_sim[1] * 1000.0, r_sim[2] * 1000.0, cur_utc
            )
            trajectory.append({
                "t_min": round(t_elapsed / 60.0, 2),
                "utc": cur_utc.isoformat(),
                "baseline_alt_km": round(alt_b, 3),
                "scenario_alt_km": round(alt_s, 3),
                "delta_alt_km": round(alt_s - alt_b, 3),
                "separation_km": round(sep_km, 3),
                "scenario_lat": round(float(lat_s), 5),
                "scenario_lon": round(float(lon_s), 5),
                "scenario_r_j2000_km": [round(float(x), 2) for x in r_sim],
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
        "propulsion_budget": {
            "dv_magnitude_mps": round(dv_mag_mps, 3),
            "propellant_used_kg": propellant_kg,
            "initial_mass_kg": round(live_mass_kg, 1),
            "isp_s": DEFAULT_ISP_S,
        },
        "orbital_comparison": {
            "baseline": elem_before,
            "scenario": elem_after,
            "delta_sma_km": round(elem_after["semi_major_axis_km"] - elem_before["semi_major_axis_km"], 3),
            "delta_inclination_deg": round(elem_after["inclination_deg"] - elem_before["inclination_deg"], 4),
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

    def __init__(self, plant_url: str | None = None) -> None:
        resolved_url = plant_url or os.getenv("PLANT_URL", "http://127.0.0.1:8001")
        self.plant_url = resolved_url.rstrip("/")
        self.audit_log: list[dict[str, Any]] = []

    def validate_policy(self, req: ActuationRequest) -> tuple[bool, str, str]:
        cmd = req.command.upper()
        tier = self.RISK_TIERS.get(cmd)
        if tier is None:
            return False, "UNKNOWN", f"Comando '{cmd}' no registrado en la matriz de gobernanza."

        if tier in ("MODERATE_RISK", "CRITICAL_RISK") and not (req.approved_by and req.approved_by.strip()):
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
        approver = req.approved_by.strip() if (req.approved_by and req.approved_by.strip()) else None
        entry: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "command": req.command.upper(),
            "params": req.params,
            "risk_tier": tier,
            "approved_by": approver or "AUTO_POLICY",
            "reason": req.reason,
            "status": "APPROVED" if allowed else "BLOCKED_BY_GOVERNANCE",
            "detail": msg,
        }
        if not allowed:
            self.audit_log.append(entry)
            return entry

        try:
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
        except httpx.HTTPError as exc:
            entry["status"] = "PLANT_OFFLINE"
            entry["detail"] = (
                f"Autorizado por gobernanza ({tier}), pero la planta HIL/SIL ({self.plant_url}) "
                f"no responde ({exc.__class__.__name__}). Arranca 'python -m iss_plant_sim.app'."
            )
            self.audit_log.append(entry)
            return entry

        entry["status"] = "EXECUTED"
        entry["plant_receipt"] = plant_res.get("receipt")
        self.audit_log.append(entry)
        return entry