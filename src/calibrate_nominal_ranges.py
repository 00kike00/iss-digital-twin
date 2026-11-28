from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from iss_digital_twin.channels import ISS_CHANNELS

# Canales discretos / contadores donde los percentiles no aplican
DISCRETE_PUIS = {
    "TIME_000001",
    "USLAB000001",
    "USLAB000002",
    "USLAB000003",
    "USLAB000004",
    "USLAB000012",
    "USLAB000086",
}

# Componentes vectoriales o ángulos cíclicos (se caracterizan por cota física, no P05-P95)
CYCLIC_OR_VECTOR_PUIS = {
    "USLAB000018", "USLAB000019", "USLAB000020", "USLAB000021",  # Cuaterniones
    "USLAB000032", "USLAB000033", "USLAB000034",                 # Posición X, Y, Z
    "USLAB000035", "USLAB000036", "USLAB000037",                 # Velocidad Vx, Vy, Vz
    "S0000001", "S0000002", "S0000003", "S0000004",              # TRRJ y SARJ
    "S4000007", "S4000008", "S6000007", "S6000008",              # BGA Estribor
    "P4000007", "P4000008", "P6000007", "P6000008",              # BGA Babor
}


def main() -> None:
    clean_dir = Path("data/parquet_clean")
    ev = pd.read_parquet(clean_dir / "telemetry_events.parquet")
    ctx = pd.read_parquet(clean_dir / "context_1hz.parquet")

    # Filtrar solo muestras válidas
    ev_valid = ev[(~ev["stale"]) & ev["val_converted"].notna()].copy()

    rows: list[dict[str, Any]] = []

    for pui, meta in ISS_CHANNELS.items():
        sub = ev_valid[ev_valid["pui"] == pui]["val_converted"]
        n = int(len(sub))
        unit = meta.get("unit", "")
        name = meta.get("name", pui)
        subsystem = meta.get("subsystem", "")

        if n == 0:
            rows.append({
                "pui": pui,
                "subsystem": subsystem,
                "name": name,
                "unit": unit,
                "method": "sin_muestras",
                "muestras": 0,
                "nominal_calibrado": meta.get("nominal", "Sin datos"),
                "p01": None, "p05": None, "p50": None, "p95": None, "p99": None,
            })
            continue

        # 1. Canales discretos / estados / reloj
        if pui in DISCRETE_PUIS or (sub.nunique() <= 5 and unit in ("", "estado", "bool")):
            if pui == "TIME_000001":
                nominal_str = f"Monotónico 32 Hz ({float(sub.min()):.0f} – {float(sub.max()):.0f} ticks)"
            else:
                dist = (sub.value_counts(normalize=True) * 100.0).round(1).to_dict()
                dist_txt = ", ".join(f"{k:g} ({v}%)" for k, v in dist.items())
                nominal_str = f"Estados: {dist_txt}"

            rows.append({
                "pui": pui,
                "subsystem": subsystem,
                "name": name,
                "unit": unit,
                "method": "discreto_estados",
                "muestras": n,
                "nominal_calibrado": nominal_str,
                "p01": None, "p05": None, "p50": None, "p95": None, "p99": None,
            })
            continue

        # 2. Componentes vectoriales o ángulos cíclicos
        if pui in CYCLIC_OR_VECTOR_PUIS:
            vmin, vmax = float(sub.min()), float(sub.max())
            rows.append({
                "pui": pui,
                "subsystem": subsystem,
                "name": name,
                "unit": unit,
                "method": "ciclico_vectorial",
                "muestras": n,
                "nominal_calibrado": f"Envolvente [{vmin:.2f}, {vmax:.2f}] {unit}".strip(),
                "p01": round(vmin, 4),
                "p05": None,
                "p50": round(float(sub.median()), 4),
                "p95": None,
                "p99": round(vmax, 4),
            })
            continue

        # 3. Magnitudes físicas continuas -> Percentiles P05–P95 (y P01/P99 para alertas)
        q = np.percentile(sub.to_numpy(dtype=float), [1, 5, 50, 95, 99])
        p01, p05, p50, p95, p99 = [round(float(x), 4) for x in q]
        nominal_str = f"{p05:.2f} – {p95:.2f} {unit}".strip()

        rows.append({
            "pui": pui,
            "subsystem": subsystem,
            "name": name,
            "unit": unit,
            "method": "percentil_P05_P95",
            "muestras": n,
            "nominal_calibrado": nominal_str,
            "p01": p01,
            "p05": p05,
            "p50": p50,
            "p95": p95,
            "p99": p99,
        })

    # 4. Invariantes orbitales derivados (desde context_1hz en AOS)
    ctx_aos = ctx[ctx["link_state"] == "AOS"].copy()
    if not ctx_aos.empty:
        r_norm = np.sqrt(ctx_aos["r_x"] ** 2 + ctx_aos["r_y"] ** 2 + ctx_aos["r_z"] ** 2)
        invariants = {
            "ALTITUD_WGS84": ("Altitud geodésica ISS", "km", ctx_aos["alt_km"]),
            "RADIO_ORBITAL": ("Radio geocéntrico ||r||", "km", r_norm),
        }
        if {"v_x", "v_y", "v_z"}.issubset(ctx_aos.columns):
            v_norm = np.sqrt(ctx_aos["v_x"] ** 2 + ctx_aos["v_y"] ** 2 + ctx_aos["v_z"] ** 2)
            invariants["VELOCIDAD_ORBITAL"] = ("Rapidez inercial ||v||", "km/s", v_norm)

        for code, (label, unit, series) in invariants.items():
            s_clean = series.dropna()
            if len(s_clean) > 0:
                q = np.percentile(s_clean.to_numpy(dtype=float), [1, 5, 50, 95, 99])
                p01, p05, p50, p95, p99 = [round(float(x), 4) for x in q]
                rows.append({
                    "pui": code,
                    "subsystem": "GNC_DERIVED",
                    "name": label,
                    "unit": unit,
                    "method": "percentil_P05_P95",
                    "muestras": int(len(s_clean)),
                    "nominal_calibrado": f"{p05:.2f} – {p95:.2f} {unit}",
                    "p01": p01, "p05": p05, "p50": p50, "p95": p95, "p99": p99,
                })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(clean_dir / "nominal_ranges.csv", index=False)
    df_out.to_json(clean_dir / "nominal_ranges.json", orient="records", indent=2, force_ascii=False)

    print(df_out[["pui", "subsystem", "name", "method", "nominal_calibrado"]].to_string(index=False))
    print(f"\nExportados {len(df_out)} perfiles nominales en '{clean_dir}/nominal_ranges.[csv|json]'.")


if __name__ == "__main__":
    main()