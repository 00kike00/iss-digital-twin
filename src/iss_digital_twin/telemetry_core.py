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

    def attach_sink(self, sink: Optional[TelemetrySink]) -> None:
        with self._lock:
            self._sink = sink

    def emit_system_event(
        self, event_type: str, detail: str, error_code: Optional[int] = None
    ) -> None:
        with self._lock:
            sink = self._sink
        if sink is not None:
            sink.record_system_event(
                datetime.now(timezone.utc), event_type, detail, error_code
            )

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
        with self._lock:
            self.last_error_code = code
            sink = self._sink
        if sink is not None:
            sink.record_system_event(
                datetime.now(timezone.utc), "LS_ERROR", message, code
            )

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

            # En NASA ISSLIVE, "24" es el código nominal activo; otros códigos (ej. "9") indican dato degradado/stale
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

        if sink is not None:
            if gap_s is not None:
                sink.record_system_event(
                    recv_utc,
                    "PACKET_GAP",
                    f"Hueco sin paquetes de {gap_s:.1f} s",
                    None,
                )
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
            if self._committed_vec is not None:
                vals_out.update(self._committed_vec)

            state_age_s = (
                (now_mono - self.last_state_vec_ts)
                if self.last_state_vec_ts > 0
                else 0.0
            )

            # Si Lightstreamer no está conectado (o lleva >20s STALLED), cayó nuestra conexión -> TWIN_OFFLINE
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

            return {
                "values": vals_out,
                "stale": dict(self.stale),
                "signal_aos": is_aos,
                "link_state": link_state,
                "ls_status": self.ls_status,
                "state_age_s": state_age_s,
                "iss_gmt_display": self.iss_gmt_display,
                "crew": self.crew,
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
        # Espera inicial de gracia al conectar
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