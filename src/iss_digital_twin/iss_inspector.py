import json
import time
from datetime import datetime, timezone
from lightstreamer.client import (
    LightstreamerClient,
    Subscription,
    SubscriptionListener,
    ClientListener,
)

# Catálogo de canales públicos de NASA ISSLIVE (PUI -> Descripción y unidades)
ISS_CHANNELS = {
    # Tiempo y estado de enlace (AOS/LOS)
    "TIME_000001": "GMT / Estado de señal (Status.Class: 24 = LOS)",
    # GNC - Vector de estado J2000 ECI
    "USLAB000032": "Posición X J2000 (km)",
    "USLAB000033": "Posición Y J2000 (km)",
    "USLAB000034": "Posición Z J2000 (km)",
    "USLAB000035": "Velocidad Vx J2000 (km/s)",
    "USLAB000036": "Velocidad Vy J2000 (km/s)",
    "USLAB000037": "Velocidad Vz J2000 (km/s)",
    # GNC - Actitud (Cuaterniones J2000 -> Cuerpo) y velocidades angulares
    "USLAB000018": "Cuaternión Actitud Q0 (escalar)",
    "USLAB000019": "Cuaternión Actitud Q1 (X)",
    "USLAB000020": "Cuaternión Actitud Q2 (Y)",
    "USLAB000021": "Cuaternión Actitud Q3 (Z)",
    "USLAB000022": "Velocidad Angular Roll X (deg/s)",
    "USLAB000023": "Velocidad Angular Pitch Y (deg/s)",
    "USLAB000024": "Velocidad Angular Yaw Z (deg/s)",
    "USLAB000012": "Modo de Control de Actitud GNC",
    # GNC - Giroscopios de Control de Momento (CMGs)
    "USLAB000025": "CMG-1 Estado / Online",
    "USLAB000026": "CMG-2 Estado / Online",
    "USLAB000027": "CMG-3 Estado / Online",
    "USLAB000028": "CMG-4 Estado / Online",
    "USLAB000029": "CMG Saturación Momento Total (%)",
    "USLAB000010": "CMG Momento Angular Acumulado (ft-lb-s)",
    # EPS - Juntas Rotatorias de Paneles Solares (SARJ y BGA)
    "S0000003": "SARJ Estribor (Starboard) Ángulo (deg)",
    "S0000004": "SARJ Babor (Port) Ángulo (deg)",
    "S4000007": "Panel Solar 1A BGA Ángulo (deg)",
    "S4000008": "Panel Solar 3A BGA Ángulo (deg)",
    "S6000007": "Panel Solar 1B BGA Ángulo (deg)",
    "S6000008": "Panel Solar 3B BGA Ángulo (deg)",
    "P4000007": "Panel Solar 2A BGA Ángulo (deg)",
    "P4000008": "Panel Solar 4A BGA Ángulo (deg)",
    "P6000007": "Panel Solar 2B BGA Ángulo (deg)",
    "P6000008": "Panel Solar 4B BGA Ángulo (deg)",
    # EPS - Potencia eléctrica (Voltajes y Corrientes de Baterías/Canales)
    "S4000001": "Canal 1A Voltaje (V)",
    "S4000002": "Canal 1A Corriente (A)",
    "S4000004": "Canal 3A Voltaje (V)",
    "S4000005": "Canal 3A Corriente (A)",
    "P4000001": "Canal 2A Voltaje (V)",
    "P4000002": "Canal 2A Corriente (A)",
    "P4000004": "Canal 4A Voltaje (V)",
    "P4000005": "Canal 4A Corriente (A)",
    # Térmica Externa (Bucles de Amoníaco)
    "S1000001": "Bucle Térmico A Flujo Amoníaco (kg/hr)",
    "S1000004": "Radiador Estribor Ángulo TRRJ (deg)",
    "P1000001": "Bucle Térmico B Flujo Amoníaco (kg/hr)",
    "P1000004": "Radiador Babor Ángulo TRRJ (deg)",
    # ECLSS - Soporte Vital en Cabina (US Lab y Node 3)
    "USLAB000053": "Presión Total Cabina US Lab (mmHg)",
    "USLAB000054": "Temperatura Aire Cabina US Lab (deg C)",
    "USLAB000055": "Presión Parcial O2 (mmHg)",
    "USLAB000056": "Presión Parcial N2 (mmHg)",
    "USLAB000057": "Presión Parcial CO2 (mmHg)",
    "USLAB000058": "Masa Total Estación Estimada (kg)",
    "NODE3000001": "Generador Oxígeno (OGS) Estado",
    "NODE3000005": "Procesador Agua (WPA) Estado",
    "AIRLOCK000049": "Presión Esclusa Quest (mmHg)",
}


class ConnectionLogger(ClientListener):
    def onStatusChange(self, status):
        print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] Estado conexión: {status}")


class TelemetryInspectorListener(SubscriptionListener):
    def __init__(self, log_file: str = "iss_raw_log.jsonl"):
        self.log_file = log_file
        self.msg_count = 0

    def onItemUpdate(self, item_update):
        pui = item_update.getItemName()
        value = item_update.getValue("Value")
        ts = item_update.getValue("TimeStamp")
        status_class = item_update.getValue("Status.Class")

        desc = ISS_CHANNELS.get(pui, "Canal desconocido")
        signal_state = "LOS/STALE" if status_class == "24" else "AOS"
        self.msg_count += 1

        now_iso = datetime.now(timezone.utc).isoformat()
        print(f"#{self.msg_count:05d} | {signal_state:9s} | {pui:13s} = {str(value):14s} | {desc}")

        record = {
            "utc": now_iso,
            "iss_ts": ts,
            "pui": pui,
            "desc": desc,
            "value": value,
            "status_class": status_class,
        }
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


def main():
    client = LightstreamerClient("https://push.lightstreamer.com", "ISSLIVE")
    client.addListener(ConnectionLogger())

    sub = Subscription(
        mode="MERGE",
        items=list(ISS_CHANNELS.keys()),
        fields=["Value", "TimeStamp", "Status.Class"],
    )
    sub.addListener(TelemetryInspectorListener())

    client.subscribe(sub)
    client.connect()

    print("Escuchando telemetría en vivo de la ISS... (Ctrl+C para detener)\n")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nDesconectando de NASA ISSLIVE...")
        client.unsubscribe(sub)
        client.disconnect()


if __name__ == "__main__":
    main()