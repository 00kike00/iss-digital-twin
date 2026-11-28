import os
import sys
import argparse
import signal
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pymap3d as pm

from .physics import (
    advance_state_vector,
    compute_beta_and_orbital_phase,
    compute_sun_and_eclipse,
    propagate_horizons,
)
from .telemetry_core import ISSLiveClientManager, SharedISSState

EVENTS_SCHEMA = pa.schema(
    [
        ("session_id", pa.string()),
        ("recv_utc", pa.timestamp("us", tz="UTC")),
        ("nasa_ts_hours", pa.float64()),
        ("pui", pa.string()),
        ("raw_val", pa.string()),
        ("val_converted", pa.float64()),
        ("status_class", pa.string()),
        ("stale", pa.bool_()),
    ]
)

CONTEXT_SCHEMA = pa.schema(
    [
        ("session_id", pa.string()),
        ("utc", pa.timestamp("us", tz="UTC")),
        ("link_state", pa.string()),
        ("ls_status", pa.string()),
        ("state_age_s", pa.float64()),
        ("in_eclipse", pa.bool_()),
        ("lat", pa.float64()),
        ("lon", pa.float64()),
        ("alt_km", pa.float64()),
        ("r_x", pa.float64()),
        ("r_y", pa.float64()),
        ("r_z", pa.float64()),
        ("v_x", pa.float64()),
        ("v_y", pa.float64()),
        ("v_z", pa.float64()),
        ("sun_x", pa.float64()),
        ("sun_y", pa.float64()),
        ("sun_z", pa.float64()),
        ("beta_deg", pa.float64()),
        ("orbital_phase_deg", pa.float64()),
        ("sec_since_eclipse_entry", pa.float64()),
    ]
)

PREDICTIONS_SCHEMA = pa.schema(
    [
        ("session_id", pa.string()),
        ("origin_utc", pa.timestamp("us", tz="UTC")),
        ("state_age_s", pa.float64()),
        ("horizon_s", pa.int32()),
        ("target_utc", pa.timestamp("us", tz="UTC")),
        ("pred_r_x", pa.float64()),
        ("pred_r_y", pa.float64()),
        ("pred_r_z", pa.float64()),
        ("pred_lat", pa.float64()),
        ("pred_lon", pa.float64()),
        ("pred_alt_km", pa.float64()),
        ("pred_in_eclipse", pa.bool_()),
    ]
)

SYS_EVENTS_SCHEMA = pa.schema(
    [
        ("session_id", pa.string()),
        ("utc", pa.timestamp("us", tz="UTC")),
        ("event_type", pa.string()),
        ("detail", pa.string()),
        ("error_code", pa.int32()),
    ]
)


class ParquetRecorder:
    def __init__(
        self,
        state: SharedISSState,
        output_dir: Path | str = Path("data/parquet"),
        flush_interval_s: float = 60.0,
        prediction_interval_s: float = 10.0,
        horizons_s: tuple[int, ...] = (60, 300, 900, 2700),
    ):
        self.state = state
        self.output_dir = Path(output_dir)
        self.flush_interval_s = flush_interval_s
        self.prediction_interval_s = prediction_interval_s
        self.horizons_s = horizons_s
        self.session_id = str(uuid.uuid4())

        self._buf_lock = threading.Lock()
        self._events_buf: List[Dict[str, Any]] = []
        self._context_buf: List[Dict[str, Any]] = []
        self._predictions_buf: List[Dict[str, Any]] = []
        self._sys_events_buf: List[Dict[str, Any]] = []
        self._part_seq = 0

        self.total_events_written = 0
        self.total_context_written = 0
        self.total_predictions_written = 0

        self._prev_in_eclipse: Optional[bool] = None
        self._last_eclipse_entry_utc: Optional[datetime] = None
        self._last_pred_mono = 0.0

        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state.attach_sink(self)
        self.record_system_event(
            datetime.now(timezone.utc),
            "RECORDER_START",
            f"session_id={self.session_id} dir={self.output_dir}",
        )
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._loop, name="parquet-recorder", daemon=True
        )
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0)
        self.record_system_event(
            datetime.now(timezone.utc),
            "RECORDER_STOP",
            f"session_id={self.session_id}",
        )
        self.state.attach_sink(None)
        self.flush()

    # --- Hooks de eventos asíncronos (TelemetrySink) ---

    def record_telemetry_event(
        self,
        recv_utc: datetime,
        nasa_ts_hours: Optional[float],
        pui: str,
        raw_val: Optional[str],
        val_converted: Optional[float],
        status_class: Optional[str],
        stale: bool,
    ) -> None:
        row = {
            "session_id": self.session_id,
            "recv_utc": recv_utc,
            "nasa_ts_hours": nasa_ts_hours,
            "pui": pui,
            "raw_val": raw_val,
            "val_converted": val_converted,
            "status_class": status_class,
            "stale": stale,
        }
        with self._buf_lock:
            self._events_buf.append(row)

    def record_system_event(
        self,
        utc: datetime,
        event_type: str,
        detail: str,
        error_code: Optional[int] = None,
    ) -> None:
        row = {
            "session_id": self.session_id,
            "utc": utc,
            "event_type": event_type,
            "detail": detail,
            "error_code": error_code,
        }
        with self._buf_lock:
            self._sys_events_buf.append(row)

    # --- Muestreo periódico de contexto (~1 Hz) y predicciones ---

    def _sample_context_and_predictions(self, now_mono: float) -> None:
        snap = self.state.snapshot()
        vals = snap["values"]
        state_age_s = snap["state_age_s"]

        def v(pui: str, default: float = 0.0) -> float:
            val = vals.get(pui)
            return float(val) if val is not None else default

        r_vec = np.array([v("USLAB000032"), v("USLAB000033"), v("USLAB000034")])
        v_vec = np.array([v("USLAB000035"), v("USLAB000036"), v("USLAB000037")])
        if float(np.linalg.norm(r_vec)) < 6000.0:
            return

        if state_age_s > 2.0:
            r_vec, v_vec = advance_state_vector(r_vec, v_vec, state_age_s)

        now_utc = datetime.now(timezone.utc)
        lat, lon, alt_m = pm.eci2geodetic(
            r_vec[0] * 1000.0, r_vec[1] * 1000.0, r_vec[2] * 1000.0, now_utc
        )
        alt_km = float(alt_m) / 1000.0

        sun_dir, in_eclipse = compute_sun_and_eclipse(r_vec, now_utc)
        beta_deg, orbital_phase_deg = compute_beta_and_orbital_phase(
            r_vec, v_vec, sun_dir
        )

        if self._prev_in_eclipse is False and in_eclipse is True:
            self._last_eclipse_entry_utc = now_utc
        self._prev_in_eclipse = in_eclipse

        sec_since_eclipse: Optional[float] = None
        if self._last_eclipse_entry_utc is not None:
            sec_since_eclipse = (
                now_utc - self._last_eclipse_entry_utc
            ).total_seconds()

        ctx_row = {
            "session_id": self.session_id,
            "utc": now_utc,
            "link_state": snap["link_state"],
            "ls_status": snap["ls_status"],
            "state_age_s": float(state_age_s),
            "in_eclipse": in_eclipse,
            "lat": float(lat),
            "lon": float(lon),
            "alt_km": alt_km,
            "r_x": float(r_vec[0]),
            "r_y": float(r_vec[1]),
            "r_z": float(r_vec[2]),
            "v_x": float(v_vec[0]),
            "v_y": float(v_vec[1]),
            "v_z": float(v_vec[2]),
            "sun_x": float(sun_dir[0]),
            "sun_y": float(sun_dir[1]),
            "sun_z": float(sun_dir[2]),
            "beta_deg": beta_deg,
            "orbital_phase_deg": orbital_phase_deg,
            "sec_since_eclipse_entry": sec_since_eclipse,
        }

        pred_rows: List[Dict[str, Any]] = []
        if (now_mono - self._last_pred_mono) >= self.prediction_interval_s:
            self._last_pred_mono = now_mono
            preds = propagate_horizons(
                r_vec, v_vec, now_utc, horizons_s=self.horizons_s, dt=5.0
            )
            for p in preds:
                pred_rows.append(
                    {
                        "session_id": self.session_id,
                        "origin_utc": now_utc,
                        "state_age_s": float(state_age_s),
                        **p,
                    }
                )

        with self._buf_lock:
            self._context_buf.append(ctx_row)
            if pred_rows:
                self._predictions_buf.extend(pred_rows)

    def _loop(self) -> None:
        last_flush = time.monotonic()
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                self._sample_context_and_predictions(t0)

                if (t0 - last_flush) >= self.flush_interval_s:
                    self.flush()
                    last_flush = time.monotonic()
            except Exception as exc:
                print(f"[RECORDER] Error en ciclo de volcado: {exc}")
                self.record_system_event(
                    datetime.now(timezone.utc), "RECORDER_ERR", str(exc)
                )

            elapsed = time.monotonic() - t0
            sleep_for = max(0.05, 1.0 - elapsed)
            self._stop_event.wait(sleep_for)

    def _write_table(
        self,
        table_name: str,
        rows: List[Dict[str, Any]],
        schema: pa.Schema,
        stamp: datetime,
        seq: int,
    ) -> int:
        if not rows:
            return 0
        part_dir = self.output_dir / table_name / f"date={stamp:%Y-%m-%d}"
        part_dir.mkdir(parents=True, exist_ok=True)
        file_path = (
            part_dir
            / f"part_{self.session_id[:8]}_{stamp:%Y%m%dT%H%M%SZ}_{seq:04d}.parquet"
        )
        arrow_table = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(arrow_table, file_path, compression="zstd")
        return len(rows)

    def flush(self) -> None:
        with self._buf_lock:
            ev_rows = self._events_buf
            ctx_rows = self._context_buf
            pred_rows = self._predictions_buf
            sys_rows = self._sys_events_buf

            self._events_buf = []
            self._context_buf = []
            self._predictions_buf = []
            self._sys_events_buf = []
            self._part_seq += 1
            seq = self._part_seq

        stamp = datetime.now(timezone.utc)
        self.total_events_written += self._write_table(
            "telemetry_events", ev_rows, EVENTS_SCHEMA, stamp, seq
        )
        self.total_context_written += self._write_table(
            "context_1hz", ctx_rows, CONTEXT_SCHEMA, stamp, seq
        )
        self.total_predictions_written += self._write_table(
            "predictions", pred_rows, PREDICTIONS_SCHEMA, stamp, seq
        )
        self._write_table("system_events", sys_rows, SYS_EVENTS_SCHEMA, stamp, seq)


def run_standalone() -> None:
    parser = argparse.ArgumentParser(
        description="Grabador headless de telemetría NASA ISSLIVE a Parquet"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/parquet"),
        help="Directorio raíz de salida para los archivos Parquet",
    )
    parser.add_argument(
        "--flush-sec",
        type=float,
        default=60.0,
        help="Intervalo de volcado a disco en segundos (por defecto: 60)",
    )
    args = parser.parse_args()

    state = SharedISSState()
    recorder = ParquetRecorder(
        state=state,
        output_dir=args.out,
        flush_interval_s=args.flush_sec,
    )
    manager = ISSLiveClientManager(state=state)

    stop_cli = threading.Event()

    def _handle_sig(signum, frame):
        if stop_cli.is_set():
            os._exit(1)
        print("\n[RECORDER] Señal recibida, volcando buffers y cerrando...", flush=True)
        stop_cli.set()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_sig)

    recorder.start()
    manager.start()
    print(
        f"[RECORDER] Grabando en '{args.out}' (session={recorder.session_id[:8]}). Pulsa Ctrl+C para detener.",
        flush=True,
    )

    last_status_print = time.monotonic()
    try:
        while not stop_cli.wait(0.5):
            now_mono = time.monotonic()
            if (now_mono - last_status_print) >= 30.0:
                last_status_print = now_mono
                snap = state.snapshot()
                print(
                    f"[RECORDER] enlace={snap['link_state']} ({snap['ls_status']}) | "
                    f"state_age={snap['state_age_s']:.1f}s | "
                    f"eventos_escritos={recorder.total_events_written} | "
                    f"ctx_escritos={recorder.total_context_written}",
                    flush=True,
                )
    finally:
        manager.stop()
        recorder.stop()
        print(
            f"[RECORDER] Finalizado. Total escritos -> "
            f"eventos={recorder.total_events_written}, "
            f"contexto={recorder.total_context_written}, "
            f"predicciones={recorder.total_predictions_written}",
            flush=True,
        )
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    run_standalone()