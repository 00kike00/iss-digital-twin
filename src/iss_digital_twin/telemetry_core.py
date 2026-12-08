import math
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np
from lightstreamer.client import (
    ClientListener,
    LightstreamerClient,
    Subscription,
    SubscriptionListener,
)

from .channels import ISS_CHANNELS
from .crew_service import CrewState

ORBITAL_HEARTBEAT_PUIS = {
    "USLAB000032",
    "USLAB000033",
    "USLAB000034",
    "USLAB000035",
    "USLAB000036",
    "USLAB000037",
}


class TelemetrySink(Protocol):
    def record_telemetry_event(
        self,
        recv_utc: datetime,
        nasa_ts_hours: Optional[float],
        pui: str,
        raw_val: Optional[str],
        val_converted: Optional[float],
        status_class: Optional[str],
        stale: bool,
    ) -> None: ...

    def record_system_event(
        self,
        utc: datetime,
        event_type: str,
        detail: str,
        error_code: Optional[int] = None,
    ) -> None: ...


def convert_raw_value(pui: str, raw_val: Optional[str]) -> Optional[float]:
    if raw_val is None:
        return None
    try:
        val = float(raw_val)
        if not math.isfinite(val):
            return None
        if pui in ("USLAB000035", "USLAB000036", "USLAB000037"):
            val /= 1000.0
        elif pui == "USLAB000009":
            val *= 1.355818
        return val
    except ValueError:
        return None


def _format_duration(seconds: float) -> str:
    total_s = max(0, int(round(seconds)))
    if total_s < 60:
        return f"{total_s}s"
    mins, rem_s = divmod(total_s, 60)
    if mins < 60:
        return f"{mins:02d}m {rem_s:02d}s"
    hrs, rem_m = divmod(mins, 60)
    return f"{hrs}h {rem_m:02d}m {rem_s:02d}s"


class SharedISSState:
    def __init__(self):
        self._lock = threading.Lock()
        self.values: Dict[str, float | None] = {pui: None for pui in ISS_CHANNELS}
        self.stale: Dict[str, bool] = {pui: True for pui in ISS_CHANNELS}
        self.orbital_pui_aos: Dict[str, bool] = {
            pui: False for pui in ORBITAL_HEARTBEAT_PUIS
        }
        self.ls_status: str = "DISCONNECTED"
        self.disconnected_since: float = 0.0
        self.last_error_code: Optional[int] = None
        self.last_any_packet_ts: float = 0.0
        self.last_valid_sensor_ts: float = 0.0
        self.last_state_vec_ts: float = 0.0
        self.iss_gmt_display: str | None = None
        self.past_trail: deque = deque(maxlen=270)
        self.past_trail_j2000: deque = deque(maxlen=270)
        self._last_trail_ts: float = 0.0
        self.crew: Optional[CrewState] = None
        self._sink: Optional[TelemetrySink] = None
        self._pending_vec: Dict[str, float] = {}
        self._pending_vec_ts: float = 0.0
        self._committed_vec: Optional[Dict[str, float]] = None

        # Capa de inyección sintética en memoria (no altera Parquet ni ISSLIVE)
        self._overrides: Dict[str, Any] = {
            "enabled": False,
            "link_state": None,
            "state_age_s": None,
            "in_eclipse": None,
            "channel_values": {},
        }

        # Bitácora cronológica de eventos y detección de flancos (UTC)
        self.event_log: deque[Dict[str, Any]] = deque(maxlen=250)
        self._event_seq: int = 0
        self._prev_link_state: Optional[str] = None
        self._link_state_since: Optional[datetime] = None
        self._prev_in_eclipse: Optional[bool] = None
        self._eclipse_since: Optional[datetime] = None
        self._active_alerts: Dict[str, Dict[str, Any]] = {}

    def set_overrides(
        self,
        enabled: bool = True,
        link_state: Optional[str] = None,
        state_age_s: Optional[float] = None,
        in_eclipse: Optional[bool] = None,
        channel_values: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        clean_link = link_state if link_state in ("AOS", "NASA_LOS", "TWIN_OFFLINE") else None
        clean_age = float(state_age_s) if state_age_s is not None else None
        clean_channels: Dict[str, float] = {}
        if channel_values:
            for pui, val in channel_values.items():
                if val is not None and math.isfinite(float(val)):
                    clean_channels[str(pui).strip()] = float(val)

        now_utc = datetime.now(timezone.utc)
        with self._lock:
            self._overrides = {
                "enabled": bool(enabled),
                "link_state": clean_link,
                "state_age_s": clean_age,
                "in_eclipse": in_eclipse if isinstance(in_eclipse, bool) else None,
                "channel_values": clean_channels,
            }
            if enabled:
                self._append_event_locked(
                    utc=now_utc,
                    category="SYSTEM",
                    severity="INFO",
                    code="SYNTHETIC_INJECT",
                    title="Inyección sintética de prueba activada",
                    detail=(
                        f"link={clean_link or 'AUTO'}, age={clean_age if clean_age is not None else 'AUTO'}s, "
                        f"eclipse={in_eclipse if in_eclipse is not None else 'AUTO'}, canales={len(clean_channels)}"
                    ),
                )
            return self._copy_overrides_locked()

    def clear_overrides(self) -> Dict[str, Any]:
        now_utc = datetime.now(timezone.utc)
        with self._lock:
            was_enabled = bool(self._overrides.get("enabled"))
            self._overrides = {
                "enabled": False,
                "link_state": None,
                "state_age_s": None,
                "in_eclipse": None,
                "channel_values": {},
            }
            if was_enabled:
                self._append_event_locked(
                    utc=now_utc,
                    category="SYSTEM",
                    severity="NOMINAL",
                    code="SYNTHETIC_CLEARED",
                    title="Telemetría real restaurada",
                    detail="Desactivada la capa de prueba; el gemelo vuelve a leer el flujo vivo ISSLIVE.",
                )
            return self._copy_overrides_locked()

    def _copy_overrides_locked(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self._overrides["enabled"]),
            "link_state": self._overrides["link_state"],
            "state_age_s": self._overrides["state_age_s"],
            "in_eclipse": self._overrides["in_eclipse"],
            "channel_values": dict(self._overrides["channel_values"]),
        }

    def get_overrides(self) -> Dict[str, Any]:
        with self._lock:
            return self._copy_overrides_locked()

    def _append_event_locked(
        self,
        utc: datetime,
        category: str,
        severity: str,
        code: str,
        title: str,
        detail: str,
        duration_s: Optional[int] = None,
    ) -> None:
        self._event_seq += 1
        self.event_log.append(
            {
                "id": self._event_seq,
                "timestamp_utc": utc.isoformat(),
                "time_hms": utc.strftime("%H:%M:%S"),
                "category": category,
                "severity": severity,
                "code": code,
                "title": title,
                "detail": detail,
                "duration_s": duration_s,
                "duration_str": _format_duration(duration_s) if duration_s is not None else None,
            }
        )

    def clear_event_history(self) -> None:
        with self._lock:
            self.event_log.clear()

    def get_event_history(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(reversed(self.event_log))

    def attach_sink(self, sink: Optional[TelemetrySink]) -> None:
        with self._lock:
            self._sink = sink

    def emit_system_event(
        self, event_type: str, detail: str, error_code: Optional[int] = None
    ) -> None:
        now_utc = datetime.now(timezone.utc)
        with self._lock:
            sink = self._sink
            if event_type == "ACTUATION":
                sev = (
                    "CRITICAL"
                    if "BLOCKED" in detail
                    else ("WARNING" if "OFFLINE" in detail else "INFO")
                )
                self._append_event_locked(
                    utc=now_utc,
                    category="ACTUATION",
                    severity=sev,
                    code="HIL_COMMAND",
                    title="Despacho de actuación HIL/SIL",
                    detail=detail,
                )
            elif event_type in ("LS_SUBSCRIBED", "LS_SUB_ERROR", "LS_RECONNECT", "PACKET_GAP", "STARTUP"):
                sev_map = {
                    "LS_SUBSCRIBED": "NOMINAL",
                    "LS_SUB_ERROR": "WARNING",
                    "LS_RECONNECT": "WARNING",
                    "PACKET_GAP": "WARNING",
                    "STARTUP": "INFO",
                }
                title_map = {
                    "LS_SUBSCRIBED": "Suscripción ISSLIVE activa",
                    "LS_SUB_ERROR": "Error de suscripción ISSLIVE",
                    "LS_RECONNECT": "Reconexión automática Lightstreamer",
                    "PACKET_GAP": "Interrupción temporal de paquetes",
                    "STARTUP": "Arranque del núcleo de telemetría",
                }
                full_detail = f"{detail} (código {error_code})" if error_code is not None else detail
                self._append_event_locked(
                    utc=now_utc,
                    category="SYSTEM",
                    severity=sev_map.get(event_type, "INFO"),
                    code=event_type,
                    title=title_map.get(event_type, event_type),
                    detail=full_detail,
                )

        if sink is not None:
            sink.record_system_event(now_utc, event_type, detail, error_code)

    def set_ls_status(self, status: str) -> None:
        with self._lock:
            prev = self.ls_status
            self.ls_status = status
            if status.startswith("CONNECTED"):
                self.disconnected_since = 0.0
                self.last_error_code = None
            elif status == "DISCONNECTED" and self.disconnected_since == 0.0:
                self.disconnected_since = time.monotonic()
            sink = self._sink

        if sink is not None and prev != status:
            sink.record_system_event(
                datetime.now(timezone.utc),
                "LS_STATUS",
                f"{prev} -> {status}",
                None,
            )

    def set_ls_error(self, code: int, message: str) -> None:
        now_utc = datetime.now(timezone.utc)
        with self._lock:
            self.last_error_code = code
            sink = self._sink
            self._append_event_locked(
                utc=now_utc,
                category="SYSTEM",
                severity="WARNING",
                code="LS_ERROR",
                title=f"Error servidor Lightstreamer ({code})",
                detail=message,
            )
        if sink is not None:
            sink.record_system_event(now_utc, "LS_ERROR", message, code)

    def record_operational_transitions(
        self,
        now_utc: datetime,
        link_state: str,
        in_eclipse: bool,
        alerts: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Detecta flancos de enlace (AOS/LOS), eclipses y alertas, devolviendo el historial ordenado."""
        with self._lock:
            # 1. Transiciones de enlace Tierra-Espacio (AOS / NASA_LOS / TWIN_OFFLINE)
            if self._prev_link_state is None:
                self._prev_link_state = link_state
                self._link_state_since = now_utc
            elif link_state != self._prev_link_state:
                prev_ls = self._prev_link_state
                dur_s = (
                    int(round((now_utc - self._link_state_since).total_seconds()))
                    if self._link_state_since is not None
                    else None
                )
                dur_txt = _format_duration(dur_s) if dur_s is not None else "tiempo desconocido"

                if link_state == "AOS":
                    self._append_event_locked(
                        utc=now_utc,
                        category="LINK",
                        severity="RESOLVED",
                        code="AOS_RECOVERED",
                        title="Señal AOS recuperada",
                        detail=f"Enlace de telemetría en vivo restablecido tras {dur_txt} en {prev_ls}.",
                        duration_s=dur_s,
                    )
                elif link_state == "NASA_LOS":
                    self._append_event_locked(
                        utc=now_utc,
                        category="LINK",
                        severity="WARNING",
                        code="TDRS_LOS_ENTER",
                        title="Entrada en pérdida de señal TDRS (NASA_LOS)",
                        detail=f"Sin vectores orbitales frescos desde NASA (estado previo {prev_ls} durante {dur_txt}). Propagando órbita por RK4+J2.",
                        duration_s=dur_s,
                    )
                else:
                    self._append_event_locked(
                        utc=now_utc,
                        category="LINK",
                        severity="CRITICAL",
                        code="TWIN_OFFLINE_ENTER",
                        title="Pérdida de conexión ISSLIVE (TWIN_OFFLINE)",
                        detail=f"Interrupción del stream Lightstreamer (estado previo {prev_ls} durante {dur_txt}).",
                        duration_s=dur_s,
                    )

                self._prev_link_state = link_state
                self._link_state_since = now_utc

            # 2. Transiciones Sol / Eclipse orbital
            if self._prev_in_eclipse is None:
                self._prev_in_eclipse = in_eclipse
                self._eclipse_since = now_utc
            elif in_eclipse != self._prev_in_eclipse:
                dur_s = (
                    int(round((now_utc - self._eclipse_since).total_seconds()))
                    if self._eclipse_since is not None
                    else None
                )
                dur_txt = _format_duration(dur_s) if dur_s is not None else "tiempo desconocido"

                if in_eclipse:
                    self._append_event_locked(
                        utc=now_utc,
                        category="ORBIT",
                        severity="INFO",
                        code="ECLIPSE_ENTRY",
                        title="Entrada en eclipse orbital",
                        detail=f"La estación cruza el terminador terrestre hacia sombra tras {dur_txt} en insolación.",
                        duration_s=dur_s,
                    )
                else:
                    self._append_event_locked(
                        utc=now_utc,
                        category="ORBIT",
                        severity="NOMINAL",
                        code="ECLIPSE_EXIT",
                        title="Salida de eclipse a luz solar",
                        detail=f"Recuperada generación fotovoltaica tras {dur_txt} en sombra terrestre.",
                        duration_s=dur_s,
                    )

                self._prev_in_eclipse = in_eclipse
                self._eclipse_since = now_utc

            # 3. Apertura y resolución de alertas operativas
            tracked_alerts = {
                a["code"]: a
                for a in alerts
                if a.get("code") not in ("ALL_NOMINAL", "LINK_OFFLINE", "TDRS_LOS", "IN_ECLIPSE")
            }

            for code, alert in tracked_alerts.items():
                if code not in self._active_alerts:
                    self._active_alerts[code] = {
                        "started_at": now_utc,
                        "title": alert.get("title", code),
                        "severity": alert.get("severity", "WARNING"),
                        "subsystem": alert.get("subsystem", "GNC"),
                    }
                    self._append_event_locked(
                        utc=now_utc,
                        category="ALERT",
                        severity=alert.get("severity", "WARNING"),
                        code=code,
                        title=alert.get("title", code),
                        detail=f"[{alert.get('subsystem', 'SYS')}] {alert.get('message', '')}",
                    )

            closed_codes = [c for c in self._active_alerts if c not in tracked_alerts]
            for code in closed_codes:
                prev_info = self._active_alerts.pop(code)
                dur_s = int(round((now_utc - prev_info["started_at"]).total_seconds()))
                self._append_event_locked(
                    utc=now_utc,
                    category="ALERT",
                    severity="RESOLVED",
                    code=f"{code}_RESOLVED",
                    title=f"Alerta resuelta: {prev_info['title']}",
                    detail=f"Subsistema {prev_info['subsystem']} normalizado tras {_format_duration(dur_s)}.",
                    duration_s=dur_s,
                )

            return list(reversed(self.event_log))

    def update(
        self,
        pui: str,
        raw_val: str | None,
        status_class: str | None,
        raw_ts: str | None = None,
    ) -> None:
        recv_utc = datetime.now(timezone.utc)
        now_mono = time.monotonic()
        val_converted = convert_raw_value(pui, raw_val)

        nasa_ts_hours: Optional[float] = None
        if raw_ts is not None:
            try:
                parsed_ts = float(raw_ts)
                if math.isfinite(parsed_ts):
                    nasa_ts_hours = parsed_ts
            except ValueError:
                pass

        gap_s: Optional[float] = None
        with self._lock:
            if self.last_any_packet_ts > 0.0:
                dt_gap = now_mono - self.last_any_packet_ts
                if dt_gap > 30.0:
                    gap_s = dt_gap
            self.last_any_packet_ts = now_mono

            is_stale = (raw_val is None) or (status_class not in (None, "", "24"))
            self.stale[pui] = is_stale

            if pui in self.orbital_pui_aos:
                self.orbital_pui_aos[pui] = not is_stale

            if not is_stale and pui != "TIME_000001":
                self.last_valid_sensor_ts = now_mono
                if pui in ("USLAB000032", "USLAB000033", "USLAB000034"):
                    self.last_state_vec_ts = now_mono

            if val_converted is not None:
                self.values[pui] = val_converted
                if pui in ORBITAL_HEARTBEAT_PUIS and not is_stale:
                    self._pending_vec[pui] = val_converted
                    self._pending_vec_ts = now_mono
                if pui == "TIME_000001":
                    self.iss_gmt_display = self._format_iss_time(
                        val_converted, nasa_ts_hours
                    )

            sink = self._sink

        if gap_s is not None:
            self.emit_system_event("PACKET_GAP", f"Hueco sin paquetes de {gap_s:.1f} s")

        if sink is not None:
            sink.record_telemetry_event(
                recv_utc=recv_utc,
                nasa_ts_hours=nasa_ts_hours,
                pui=pui,
                raw_val=raw_val,
                val_converted=val_converted,
                status_class=status_class,
                stale=is_stale,
            )

    @staticmethod
    def _format_iss_time(
        ticks_32hz: float, nasa_ts_hours: Optional[float]
    ) -> str:
        if nasa_ts_hours is not None:
            try:
                year_start = datetime(
                    datetime.now(timezone.utc).year, 1, 1, tzinfo=timezone.utc
                )
                gmt_dt = year_start + timedelta(hours=nasa_ts_hours)
                return gmt_dt.strftime("%H:%M:%S GMT")
            except OverflowError:
                pass
        total_sec = int(ticks_32hz / 32.0)
        days, rem = divmod(total_sec, 86400)
        hrs, rem = divmod(rem, 3600)
        mins, secs = divmod(rem, 60)
        return f"{days}d {hrs:02d}:{mins:02d}:{secs:02d}"

    def set_crew(self, crew_state: CrewState) -> None:
        with self._lock:
            self.crew = crew_state

    def get_crew(self) -> Optional[CrewState]:
        with self._lock:
            return self.crew

    def record_trail_point(
        self, now_ts: float, lat: float, lon: float, r_vec: np.ndarray
    ) -> Tuple[List[List[float]], List[List[float]]]:
        with self._lock:
            pt_2d = [round(lat, 4), round(lon, 4)]
            if now_ts - self._last_trail_ts >= 10.0:
                if not self.past_trail or self.past_trail[-1] != pt_2d:
                    self.past_trail.append(pt_2d)
                    self.past_trail_j2000.append(
                        [
                            round(float(r_vec[0]), 1),
                            round(float(r_vec[1]), 1),
                            round(float(r_vec[2]), 1),
                        ]
                    )
                self._last_trail_ts = now_ts
            return list(self.past_trail), list(self.past_trail_j2000)

    def needs_reconnect(self) -> Tuple[bool, str]:
        with self._lock:
            now_mono = time.monotonic()
            if self.ls_status == "DISCONNECTED":
                wait_s = 12.0 if self.last_error_code == 39 else 4.0
                elapsed = (
                    now_mono - self.disconnected_since
                    if self.disconnected_since > 0
                    else wait_s
                )
                if elapsed >= wait_s:
                    return True, f"DISCONNECTED (code={self.last_error_code})"
                return False, self.ls_status

            if (
                self.ls_status.startswith("CONNECTED")
                and self.last_any_packet_ts > 0
                and (now_mono - self.last_any_packet_ts) > 1200.0
            ):
                return True, "socket silencioso (>1200s sin paquetes)"
            return False, self.ls_status

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            now_mono = time.monotonic()

            if len(self._pending_vec) == 6 and (
                self._committed_vec is None
                or (now_mono - self._pending_vec_ts) >= 0.15
            ):
                self._committed_vec = dict(self._pending_vec)
                self.last_state_vec_ts = self._pending_vec_ts

            vals_out = dict(self.values)
            stale_out = dict(self.stale)
            if self._committed_vec is not None:
                vals_out.update(self._committed_vec)

            state_age_s = (
                (now_mono - self.last_state_vec_ts)
                if self.last_state_vec_ts > 0
                else 0.0
            )

            ls_connected = self.ls_status.startswith("CONNECTED") or (
                self.ls_status == "STALLED"
                and self.last_any_packet_ts > 0
                and (now_mono - self.last_any_packet_ts) < 20.0
            )

            any_orbital_aos = any(self.orbital_pui_aos.values())
            fresh_orbital_vec = (
                self.last_state_vec_ts > 0
                and state_age_s <= 35.0
                and any_orbital_aos
            )

            if not ls_connected:
                link_state = "TWIN_OFFLINE"
                is_aos = False
            elif fresh_orbital_vec:
                link_state = "AOS"
                is_aos = True
            else:
                link_state = "NASA_LOS"
                is_aos = False

            # Aplicar capa de inyección sintética si está activa
            ov = self._overrides
            override_active = bool(ov.get("enabled"))
            override_in_eclipse: Optional[bool] = None
            if override_active:
                for pui, ov_val in ov["channel_values"].items():
                    vals_out[pui] = ov_val
                    if pui in stale_out:
                        stale_out[pui] = False
                if ov["state_age_s"] is not None:
                    state_age_s = float(ov["state_age_s"])
                if ov["link_state"] is not None:
                    link_state = ov["link_state"]
                    is_aos = link_state == "AOS"
                override_in_eclipse = ov["in_eclipse"]

            return {
                "values": vals_out,
                "stale": stale_out,
                "signal_aos": is_aos,
                "link_state": link_state,
                "ls_status": self.ls_status,
                "state_age_s": state_age_s,
                "iss_gmt_display": self.iss_gmt_display,
                "crew": self.crew,
                "override_active": override_active,
                "override_in_eclipse": override_in_eclipse,
                "overrides": self._copy_overrides_locked(),
            }


class _LSConnectionLogger(ClientListener):
    def __init__(self, state: SharedISSState):
        self._state = state

    def onStatusChange(self, status: str):
        self._state.set_ls_status(status)
        print(f"[ISSLIVE] Conexión: {status}")

    def onServerError(self, code: int, message: str):
        self._state.set_ls_error(code, message)
        print(f"[ISSLIVE] Error ({code}): {message}")


class _TwinListener(SubscriptionListener):
    def __init__(self, state: SharedISSState):
        self._state = state

    def onSubscription(self):
        self._state.emit_system_event("LS_SUBSCRIBED", "Suscripción aceptada por NASA")
        print("[ISSLIVE] Suscripción aceptada por NASA")

    def onSubscriptionError(self, code: int, message: str):
        self._state.emit_system_event("LS_SUB_ERROR", message, code)
        print(f"[ISSLIVE] Error de suscripción ({code}): {message}")

    def onItemUpdate(self, item_update):
        self._state.update(
            pui=item_update.getItemName(),
            raw_val=item_update.getValue("Value"),
            status_class=item_update.getValue("Status.Class"),
            raw_ts=item_update.getValue("TimeStamp"),
        )


class ISSLiveClientManager:
    """Gestiona la conexión Lightstreamer y su watchdog en hilo propio (sin depender de FastAPI)."""

    def __init__(self, state: Optional[SharedISSState] = None):
        self.state = state or SharedISSState()
        self._client = LightstreamerClient("https://push.lightstreamer.com", "ISSLIVE")
        self._client.addListener(_LSConnectionLogger(self.state))

        self._sub = Subscription(
            mode="MERGE",
            items=list(ISS_CHANNELS.keys()),
            fields=["Value", "TimeStamp", "Status.Class"],
        )
        self._sub.addListener(_TwinListener(self.state))
        self._client.subscribe(self._sub)

        self._stop_event = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._stop_event.clear()
        self.state.emit_system_event("STARTUP", "Iniciando cliente Lightstreamer ISSLIVE")
        self._client.connect()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop, name="isslive-watchdog", daemon=True
        )
        self._watchdog_thread.start()

    def _watchdog_loop(self) -> None:
        if self._stop_event.wait(5.0):
            return
        while not self._stop_event.is_set():
            should_retry, reason = self.state.needs_reconnect()
            if should_retry:
                print(f"[ISSLIVE] Reconectando Lightstreamer ({reason})...")
                self.state.emit_system_event("LS_RECONNECT", reason)
                try:
                    if reason.startswith("socket silencioso"):
                        self._client.disconnect()
                        if self._stop_event.wait(1.0):
                            return
                    self._client.connect()
                except Exception as exc:
                    print(f"[ISSLIVE] Error al reconectar: {exc}")
                    self.state.emit_system_event("LS_RECONNECT_ERR", str(exc))
            self._stop_event.wait(3.0)

    def stop(self) -> None:
        self._stop_event.set()
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=2.0)
        self.state.emit_system_event("SHUTDOWN", "Deteniendo cliente Lightstreamer ISSLIVE")

        def _close_ls() -> None:
            try:
                self._client.unsubscribe(self._sub)
                self._client.disconnect()
            except Exception:
                pass

        closer = threading.Thread(target=_close_ls, daemon=True)
        closer.start()
        closer.join(timeout=1.5)