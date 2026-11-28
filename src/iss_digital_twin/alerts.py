from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Sequence

import numpy as np

@dataclass(frozen=True)
class OperationalAlert:
    code: str
    severity: str       # "NOMINAL" | "INFO" | "WARNING" | "CRITICAL"
    subsystem: str      # "ORBIT_EPS" | "COMMS" | "GNC" | "ORBIT_MODEL"
    title: str
    message: str
    recommendation: str
    highlight_3d: str | None = None  # "SOLAR_ARRAYS" | "COMMS_ANTENNA" | "CMG_CORE" | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_next_eclipse_event(
    r_km: np.ndarray,
    v_kms: np.ndarray,
    now_utc: datetime,
    in_eclipse_now: bool,
    step_rk4_fn: Callable[[np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray]],
    sun_eclipse_fn: Callable[[np.ndarray, datetime], tuple[list[float], bool]],
    max_horizon_s: int = 5700,
    dt_s: float = 15.0,
) -> dict[str, Any]:
    """Propaga una órbita completa (~95 min) para predecir la próxima transición luz/sombra."""
    if float(np.linalg.norm(r_km)) < 6000.0:
        return {
            "transition_type": None,
            "seconds_to_transition": None,
            "estimated_eclipse_duration_s": None,
        }

    r_curr = r_km.copy()
    v_curr = v_kms.copy()
    t_curr = now_utc if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)

    time_to_transition_s: int | None = None
    transition_type: str | None = None
    eclipse_duration_s: int | None = None

    steps = int(max_horizon_s // dt_s)
    for step in range(1, steps + 1):
        r_curr, v_curr = step_rk4_fn(r_curr, v_curr, dt_s)
        t_curr = t_curr + timedelta(seconds=dt_s)
        _, ecl = sun_eclipse_fn(r_curr, t_curr)

        if time_to_transition_s is None and ecl != in_eclipse_now:
            time_to_transition_s = int(step * dt_s)
            transition_type = "ECLIPSE_ENTRY" if ecl else "ECLIPSE_EXIT"

            # Si va a entrar en eclipse, seguimos propagando para estimar la duración de sombra
            if ecl:
                dur = 0
                for _ in range(int(3600 // dt_s)):
                    r_curr, v_curr = step_rk4_fn(r_curr, v_curr, dt_s)
                    t_curr = t_curr + timedelta(seconds=dt_s)
                    dur += int(dt_s)
                    _, still_ecl = sun_eclipse_fn(r_curr, t_curr)
                    if not still_ecl:
                        eclipse_duration_s = dur
                        break
            break

    return {
        "transition_type": transition_type,
        "seconds_to_transition": time_to_transition_s,
        "estimated_eclipse_duration_s": eclipse_duration_s,
    }


def evaluate_operational_alerts(
    snapshot: dict[str, Any],
    eclipse_forecast: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Evalúa el estado del gemelo y genera alertas operativas para el operador."""
    alerts: list[OperationalAlert] = []

    link_state = snapshot.get("link_state", "TWIN_OFFLINE")
    state_age_s = float(snapshot.get("state_age_s") or 0.0)
    in_eclipse = bool(snapshot.get("in_eclipse", False))
    cmg_momentum_pct = snapshot.get("cmg_momentum_pct")

    # 1. Estado del enlace tierra-espacio (AOS / NASA_LOS / TWIN_OFFLINE)
    if link_state == "TWIN_OFFLINE":
        alerts.append(
            OperationalAlert(
                code="LINK_OFFLINE",
                severity="CRITICAL",
                subsystem="COMMS",
                title="Pérdida de conexión con stream NASA ISSLIVE",
                message=f"Conector sin recepción activa ({int(state_age_s)} s). Propagando órbita en modo autónomo RK4+J2.",
                recommendation="Verificar conectividad de red local; el watchdog reintentará la suscripción automáticamente.",
                highlight_3d="COMMS_ANTENNA",
            )
        )
    elif link_state == "NASA_LOS":
        alerts.append(
            OperationalAlert(
                code="TDRS_LOS",
                severity="WARNING",
                subsystem="COMMS",
                title="Hueco de cobertura satelital TDRS (NASA_LOS)",
                message=f"Sin vectores orbitales frescos desde hace {int(state_age_s)} s. Posición estimada por propagador RK4+J2.",
                recommendation="Posponer comandos no críticos hasta recuperación de enlace AOS.",
                highlight_3d="COMMS_ANTENNA",
            )
        )

    # 2. Alerta de deriva de propagación autónoma (> 10 min sin re-sincronización)
    if state_age_s > 600.0:
        est_err_km = round(8.0 + (state_age_s / 2700.0) * 3.5, 1)
        alerts.append(
            OperationalAlert(
                code="ORBIT_DRIFT_HIGH",
                severity="WARNING",
                subsystem="ORBIT_MODEL",
                title="Propagación autónoma prolongada",
                message=f"Última efeméride NASA hace {int(state_age_s // 60)} min (incertidumbre estimada ~{est_err_km} km).",
                recommendation="Esperar re-sincronización de vector de estado antes de planificar ventanas precisas.",
                highlight_3d=None,
            )
        )

    # 3. Predicción de eclipse orbital y gestión EPS / paneles solares
    if eclipse_forecast and eclipse_forecast.get("seconds_to_transition") is not None:
        sec = int(eclipse_forecast["seconds_to_transition"])
        mins, rem_s = divmod(sec, 60)
        t_type = eclipse_forecast["transition_type"]

        if t_type == "ECLIPSE_ENTRY" and sec <= 600:
            dur_s = eclipse_forecast.get("estimated_eclipse_duration_s")
            dur_txt = f" (duración estimada: {dur_s // 60} min)" if dur_s else ""
            alerts.append(
                OperationalAlert(
                    code="ECLIPSE_IMMINENT",
                    severity="WARNING",
                    subsystem="ORBIT_EPS",
                    title=f"Entrada en eclipse en {mins:02d}m {rem_s:02d}s",
                    message=f"Transición próxima a sombra terrestre{dur_txt}. Cese de generación fotovoltaica.",
                    recommendation="Verificar carga de baterías EPS y orientación de alas solares SARJ/BGA.",
                    highlight_3d="SOLAR_ARRAYS",
                )
            )
        elif in_eclipse:
            alerts.append(
                OperationalAlert(
                    code="IN_ECLIPSE",
                    severity="INFO",
                    subsystem="ORBIT_EPS",
                    title=f"ISS en eclipse orbital (salida en {mins:02d}m {rem_s:02d}s)",
                    message="Estación en sombra terrestre; alimentación sostenida por baterías.",
                    recommendation="Monitorizar descarga de buses principales hasta salida a luz solar.",
                    highlight_3d="SOLAR_ARRAYS",
                )
            )

    # 4. Saturación de giróscopos de control de momento (CMG)
    if cmg_momentum_pct is not None:
        pct = float(cmg_momentum_pct)
        if pct >= 85.0:
            alerts.append(
                OperationalAlert(
                    code="CMG_SATURATION_HIGH",
                    severity="CRITICAL" if pct >= 92.0 else "WARNING",
                    subsystem="GNC",
                    title=f"Saturación CMG elevada ({pct:.1f} %)",
                    message="Momento angular acumulado próximo al límite de control de actitud.",
                    recommendation="Preparar maniobra de desaturación mediante propulsores o par gravitatorio.",
                    highlight_3d="CMG_CORE",
                )
            )

    # 5. Estado nominal si no hay incidencias activas
    if not alerts:
        next_txt = ""
        if eclipse_forecast and eclipse_forecast.get("seconds_to_transition") is not None:
            m = int(eclipse_forecast["seconds_to_transition"]) // 60
            ev_name = "entrada en eclipse" if eclipse_forecast["transition_type"] == "ECLIPSE_ENTRY" else "salida de eclipse"
            next_txt = f" Próxima {ev_name} en ~{m} min."
        alerts.append(
            OperationalAlert(
                code="ALL_NOMINAL",
                severity="NOMINAL",
                subsystem="ORBIT_MODEL",
                title="Operación nominal en enlace AOS",
                message=f"Telemetría sincronizada y propagador RK4+J2 en rango nominal.{next_txt}",
                recommendation="Sin acciones correctivas requeridas.",
                highlight_3d=None,
            )
        )

    return [a.to_dict() for a in alerts]