from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    clean_dir = Path("data/parquet_clean")
    out_dir = Path("docs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = pd.read_parquet(clean_dir / "context_1hz.parquet").sort_values("utc")
    pred = pd.read_parquet(clean_dir / "predictions.parquet").sort_values("origin_utc")
    metrics = pd.read_csv(clean_dir / "validation_metrics.csv")

    plt.style.use("seaborn-v0_8-whitegrid")

    # --- FIGURA 1: Error de propagación RK4+J2 vs Horizonte (MAE, P50, P95) ---
    ctx_aos = ctx[ctx["link_state"] == "AOS"][["utc", "r_x", "r_y", "r_z", "alt_km"]].sort_values("utc")
    pred_aos = pd.merge_asof(
        pred,
        ctx_aos[["utc"]].rename(columns={"utc": "orig_aos_utc"}),
        left_on="origin_utc",
        right_on="orig_aos_utc",
        direction="nearest",
        tolerance=pd.Timedelta("2s"),
    ).dropna(subset=["orig_aos_utc"])

    horizons_min, p50_list, p95_list, mae_list = [], [], [], []
    for h in sorted(pred_aos["horizon_s"].unique()):
        sub = pred_aos[pred_aos["horizon_s"] == h].sort_values("target_utc")
        m = pd.merge_asof(
            sub, ctx_aos, left_on="target_utc", right_on="utc",
            direction="nearest", tolerance=pd.Timedelta("2s")
        ).dropna(subset=["utc"])
        err = np.sqrt(
            (m["pred_r_x"] - m["r_x"]) ** 2
            + (m["pred_r_y"] - m["r_y"]) ** 2
            + (m["pred_r_z"] - m["r_z"]) ** 2
        )
        horizons_min.append(h / 60.0)
        p50_list.append(float(np.percentile(err, 50)))
        p95_list.append(float(np.percentile(err, 95)))
        mae_list.append(float(err.mean()))

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    ax.fill_between(horizons_min, p50_list, p95_list, color="#38bdf8", alpha=0.22, label="Banda interpercentil P50–P95")
    ax.plot(horizons_min, mae_list, "o-", color="#0284c7", linewidth=2.2, label="Error Medio Absoluto (MAE)")
    ax.plot(horizons_min, p50_list, "--", color="#0f766e", linewidth=1.8, label="Mediana (P50)")
    ax.plot(horizons_min, p95_list, "^:", color="#d97706", linewidth=1.8, label="Percentil 95 (P95)")
    ax.set_title("Validación del Propagador Orbital RK4 + J2 (24 h Telemetría Real NASA)", fontweight="bold")
    ax.set_xlabel("Horizonte de predicción (minutos)")
    ax.set_ylabel("Error de posición 3D ||r_pred - r_real|| (km)")
    ax.set_xticks(horizons_min)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_rk4_j2_error_horizonte.png")
    plt.close(fig)

    # --- FIGURA 2: Disponibilidad de enlace (AOS / NASA_LOS / TWIN_OFFLINE) en 24 h ---
    t_hours = (ctx["utc"] - ctx["utc"].iloc[0]).dt.total_seconds() / 3600.0
    state_num = ctx["link_state"].map({"TWIN_OFFLINE": 0, "NASA_LOS": 1, "AOS": 2}).fillna(0)

    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=300)
    ax.step(t_hours, state_num, where="post", color="#0284c7", linewidth=0.9)
    ax.fill_between(t_hours, 0, state_num, step="post", color="#38bdf8", alpha=0.25)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["TWIN_OFFLINE\n(0,32 %)", "NASA_LOS\n(12,84 %)", "AOS Activo\n(86,85 %)"])
    ax.set_xlim(0, float(t_hours.max()))
    ax.set_ylim(-0.2, 2.3)
    ax.set_xlabel("Tiempo transcurrido de captura (horas)")
    ax.set_title("Continuidad de Telemetría ISSLIVE y Huecos Satelitales TDRS (23,66 h)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_disponibilidad_enlace_24h.png")
    plt.close(fig)

    # --- FIGURA 3: Altitud geodésica WGS84 y ciclos de eclipse solar ---
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=300)
    ax.plot(t_hours, ctx["alt_km"], color="#1d4ed8", linewidth=1.2, label="Altitud geodésica WGS84 (km)")
    ecl_mask = ctx["in_eclipse"].astype(bool)
    ax.fill_between(
        t_hours, ctx["alt_km"].min() - 1, ctx["alt_km"].max() + 1,
        where=ecl_mask, color="#0f172a", alpha=0.14, label="Eclipse orbital (acierto 99,96 %)"
    )
    ax.set_ylim(ctx["alt_km"].min() - 0.5, ctx["alt_km"].max() + 0.5)
    ax.set_xlim(0, float(t_hours.max()))
    ax.set_xlabel("Tiempo transcurrido (horas)")
    ax.set_ylabel("Altitud (km)")
    ax.set_title("Evolución Orbital de Altitud y Ciclos Luz/Eclipse en 15,3 Órbitas", fontweight="bold")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_altitud_y_eclipses_24h.png")
    plt.close(fig)

    print(f"Figuras generadas en '{out_dir}/':")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()