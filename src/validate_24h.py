from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from iss_digital_twin.telemetry_core import convert_raw_value


def main() -> None:
    print("1. Cargando dataset crudo de 24 horas...")
    ev = ds.dataset("data/parquet/telemetry_events", format="parquet").to_table().to_pandas()
    ctx = ds.dataset("data/parquet/context_1hz", format="parquet").to_table().to_pandas()
    pred = ds.dataset("data/parquet/predictions", format="parquet").to_table().to_pandas()

    # Filtrar solo la sesión principal de 24h (la que tiene más filas)
    main_session = ctx["session_id"].value_counts().idxmax()
    ev = ev[ev["session_id"] == main_session].sort_values("recv_utc").copy()
    ctx = ctx[ctx["session_id"] == main_session].sort_values("utc").copy()
    pred = pred[pred["session_id"] == main_session].sort_values("origin_utc").copy()
    print(f"   Sesión principal: {main_session} ({len(ctx)} s, {len(ev)} eventos)")

    # 2. Corregir 'stale' ("24" es nominal en ISSLIVE; "9" es stale/off-scale)
    ev["stale"] = ev["raw_val"].isna() | (
        ev["status_class"].notna() & ~ev["status_class"].isin(["24", ""])
    )

    # Recalcular conversión de unidades en los canales CMG intercambiados (USLAB000009 / USLAB000010)
    mask_cmg = ev["pui"].isin(["USLAB000009", "USLAB000010"])
    ev.loc[mask_cmg, "val_converted"] = [
        convert_raw_value(p, r)
        for p, r in zip(ev.loc[mask_cmg, "pui"], ev.loc[mask_cmg, "raw_val"])
    ]

    # 3. Reconstruir 'link_state' en context_1hz
    last_any = pd.merge_asof(
        ctx[["utc"]],
        ev[["recv_utc"]].rename(columns={"recv_utc": "last_any_utc"}),
        left_on="utc",
        right_on="last_any_utc",
        direction="backward",
    )

    # Usamos los PUIs orbitales (USLAB000032..37) para saber cuándo NASA envía vectores vivos
    orbital_puis = {f"USLAB00003{i}" for i in range(2, 8)}
    valid_orb = ev[(~ev["stale"]) & (ev["pui"].isin(orbital_puis))]
    last_orb = pd.merge_asof(
        ctx[["utc"]],
        valid_orb[["recv_utc"]].rename(columns={"recv_utc": "last_orb_utc"}),
        left_on="utc",
        right_on="last_orb_utc",
        direction="backward",
    )

    age_any = (ctx["utc"] - last_any["last_any_utc"]).dt.total_seconds().fillna(9999)
    age_orb = (ctx["utc"] - last_orb["last_orb_utc"]).dt.total_seconds().fillna(9999)

    ls_ok = ctx["ls_status"].str.startswith("CONNECTED") | (
        (ctx["ls_status"] == "STALLED") & (age_any < 45.0)
    )

    # En AOS NASA actualiza los vectores orbitales cada ~10 s; si pasan >35 s sin vector nuevo, es NASA_LOS
    ctx["link_state"] = "NASA_LOS"
    ctx.loc[~ls_ok, "link_state"] = "TWIN_OFFLINE"
    ctx.loc[ls_ok & (age_orb <= 35.0), "link_state"] = "AOS"

    print("\n2. Distribución corregida de estados de enlace:")
    counts = ctx["link_state"].value_counts()
    for k, v in counts.items():
        print(f"   - {k}: {v} s ({v / len(ctx) * 100:.2f} %)")

    # Guardar dataset limpio
    out_dir = Path("data/parquet_clean")
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(ev, preserve_index=False), out_dir / "telemetry_events.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(ctx, preserve_index=False), out_dir / "context_1hz.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(pred, preserve_index=False), out_dir / "predictions.parquet", compression="zstd")

    # 4. Validación del modelo RK4 + J2 contra datos reales en AOS
    print("\n3. Métricas de validación del propagador RK4 + J2 (horizonte vs error real):")
    ctx_aos = ctx[ctx["link_state"] == "AOS"][["utc", "r_x", "r_y", "r_z", "alt_km", "in_eclipse"]].sort_values("utc")

    # Filtrar predicciones cuyo origen también estaba en AOS
    pred_aos = pd.merge_asof(
        pred.sort_values("origin_utc"),
        ctx_aos[["utc"]].rename(columns={"utc": "orig_aos_utc"}),
        left_on="origin_utc",
        right_on="orig_aos_utc",
        direction="nearest",
        tolerance=pd.Timedelta("2s"),
    ).dropna(subset=["orig_aos_utc"])

    results = []
    for h in sorted(pred_aos["horizon_s"].unique()):
        sub = pred_aos[pred_aos["horizon_s"] == h].sort_values("target_utc")
        matched = pd.merge_asof(
            sub,
            ctx_aos,
            left_on="target_utc",
            right_on="utc",
            direction="nearest",
            tolerance=pd.Timedelta("2s"),
        ).dropna(subset=["utc"])

        err_km = np.sqrt(
            (matched["pred_r_x"] - matched["r_x"]) ** 2
            + (matched["pred_r_y"] - matched["r_y"]) ** 2
            + (matched["pred_r_z"] - matched["r_z"]) ** 2
        )
        alt_err_km = np.abs(matched["pred_alt_km"] - matched["alt_km"])
        eclipse_acc = (matched["pred_in_eclipse"] == matched["in_eclipse"]).mean() * 100.0

        results.append(
            {
                "horizonte_s": int(h),
                "muestras": len(matched),
                "MAE_pos_km": round(float(err_km.mean()), 3),
                "RMSE_pos_km": round(float(np.sqrt((err_km**2).mean())), 3),
                "P95_pos_km": round(float(np.percentile(err_km, 95)), 3),
                "MAE_alt_km": round(float(alt_err_km.mean()), 3),
                "acierto_eclipse_%": round(float(eclipse_acc), 2),
            }
        )

    df_res = pd.DataFrame(results)
    print(df_res.to_string(index=False))
    df_res.to_csv(out_dir / "validation_metrics.csv", index=False)
    print(f"\nGuardado dataset limpio y métricas en '{out_dir}/'.")


if __name__ == "__main__":
    main()