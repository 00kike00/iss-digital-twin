from typing import Dict, TypedDict


class ChannelMeta(TypedDict):
    name: str
    unit: str
    subsystem: str  # SYS | GNC | EPS | TCS | ECLSS
    nominal: str
    desc: str


ISS_CHANNELS: Dict[str, ChannelMeta] = {
    # Sistema / Enlace
    "TIME_000001": {
        "name": "GMT / Estado Enlace",
        "unit": "h",
        "subsystem": "SYS",
        "nominal": "0.0 – 24.0 h (Status != 24)",
        "desc": "Reloj maestro de a bordo (GMT en horas decimales del día) y estado de cobertura con la red TDRS. Cuando Status.Class vale 24 (LOS), la ISS está sin enlace y los datos se congelan.",
    },

    # GNC - Órbita J2000 ECI
    "USLAB000032": {
        "name": "Posición X (J2000)",
        "unit": "km",
        "subsystem": "GNC",
        "nominal": "-6800 a +6800 km",
        "desc": "Coordenada X del centro de masas de la ISS en el sistema inercial geocéntrico J2000 (ejes fijos respecto a las estrellas, apuntando al equinoccio vernal).",
    },
    "USLAB000033": {
        "name": "Posición Y (J2000)",
        "unit": "km",
        "subsystem": "GNC",
        "nominal": "-6800 a +6800 km",
        "desc": "Coordenada Y en el plano ecuatorial del marco inercial J2000. Junto con X y Z define el radio orbital (~6.780 km desde el centro de la Tierra).",
    },
    "USLAB000034": {
        "name": "Posición Z (J2000)",
        "unit": "km",
        "subsystem": "GNC",
        "nominal": "-5350 a +5350 km",
        "desc": "Coordenada Z alineada con el eje de rotación norte de la Tierra. Su amplitud máxima está acotada por la inclinación orbital de la ISS (51.6°).",
    },
    "USLAB000035": {
        "name": "Velocidad Vx (J2000)",
        "unit": "km/s",
        "subsystem": "GNC",
        "nominal": "-7.7 a +7.7 km/s",
        "desc": "Componente X del vector velocidad orbital inercial. El módulo total de velocidad ronda siempre los 7.66 km/s (~27.600 km/h).",
    },
    "USLAB000036": {
        "name": "Velocidad Vy (J2000)",
        "unit": "km/s",
        "subsystem": "GNC",
        "nominal": "-7.7 a +7.7 km/s",
        "desc": "Componente Y de la velocidad inercial J2000. Un incremento brusco en el módulo de velocidad indica un encendido de reelevación orbital (reboost).",
    },
    "USLAB000037": {
        "name": "Velocidad Vz (J2000)",
        "unit": "km/s",
        "subsystem": "GNC",
        "nominal": "-6.1 a +6.1 km/s",
        "desc": "Componente Z (norte-sur) de la velocidad orbital inercial. Cruza por cero en los puntos más septentrional y meridional de cada órbita.",
    },
    "USLAB000039": {
        "name": "Masa Total Estación",
        "unit": "kg",
        "subsystem": "GNC",
        "nominal": "450.000 – 480.000 kg",
        "desc": "Masa inercial total estimada de la ISS. Cambia en escalones bruscos cuando se acopla o desacopla una nave de carga o tripulación.",
    },

    # GNC - Actitud y Control
    "USLAB000018": {
        "name": "Cuaternión LVLH Q0 (Escalar)",
        "unit": "-",
        "subsystem": "GNC",
        "nominal": "-1.0 a +1.0 (||Q|| = 1)",
        "desc": "Parte escalar (w) del cuaternión unitario que transforma vectores del marco orbital local LVLH al marco estructural de la estación sin singularidades (gimbal lock).",
    },
    "USLAB000019": {
        "name": "Cuaternión LVLH Q1 (X)",
        "unit": "-",
        "subsystem": "GNC",
        "nominal": "-1.0 a +1.0",
        "desc": "Primera componente vectorial (i) del cuaternión de actitud LVLH -> Cuerpo de la ISS.",
    },
    "USLAB000020": {
        "name": "Cuaternión LVLH Q2 (Y)",
        "unit": "-",
        "subsystem": "GNC",
        "nominal": "-1.0 a +1.0",
        "desc": "Segunda componente vectorial (j) del cuaternión de actitud LVLH -> Cuerpo de la ISS.",
    },
    "USLAB000021": {
        "name": "Cuaternión LVLH Q3 (Z)",
        "unit": "-",
        "subsystem": "GNC",
        "nominal": "-1.0 a +1.0",
        "desc": "Tercera componente vectorial (k) del cuaternión de actitud LVLH -> Cuerpo de la ISS.",
    },
    "USLAB000022": {
        "name": "Error Actitud Roll (X)",
        "unit": "deg",
        "subsystem": "GNC",
        "nominal": "0.0° (±1.0°)",
        "desc": "Desviación angular en alabeo (eje longitudinal X) entre la actitud real de la estación y la consigna del ordenador de guiado.",
    },
    "USLAB000023": {
        "name": "Error Actitud Pitch (Y)",
        "unit": "deg",
        "subsystem": "GNC",
        "nominal": "0.0° (±1.0°)",
        "desc": "Desviación angular en cabeceo (eje transversal Y) respecto a la actitud comandada.",
    },
    "USLAB000024": {
        "name": "Error Actitud Yaw (Z)",
        "unit": "deg",
        "subsystem": "GNC",
        "nominal": "0.0° (±1.0°)",
        "desc": "Desviación angular en guiñada (eje Nadir-Cenit Z) respecto a la actitud comandada.",
    },
    "USLAB000025": {
        "name": "Vel. Angular Inercial X (Roll)",
        "unit": "deg/s",
        "subsystem": "GNC",
        "nominal": "~0.000 deg/s (±0.02)",
        "desc": "Velocidad angular inercial alrededor del eje longitudinal X en marco cuerpo. En vuelo nominal LVLH es prácticamente cero.",
    },
    "USLAB000026": {
        "name": "Vel. Angular Inercial Y (Pitch)",
        "unit": "deg/s",
        "subsystem": "GNC",
        "nominal": "~ -0.065 deg/s",
        "desc": "Velocidad angular inercial alrededor del eje transversal Y. Para mantener la panza apuntando siempre a la Tierra (LVLH), la ISS rota 360° cada 92 min (~0.065°/s).",
    },
    "USLAB000027": {
        "name": "Vel. Angular Inercial Z (Yaw)",
        "unit": "deg/s",
        "subsystem": "GNC",
        "nominal": "~0.000 deg/s (±0.02)",
        "desc": "Velocidad angular inercial alrededor del eje Z. Aumenta temporalmente durante maniobras de acoplamiento o cambios de actitud (TEA).",
    },
    "USLAB000012": {
        "name": "Modo Control Actitud",
        "unit": "code",
        "subsystem": "GNC",
        "nominal": "3 (Attitude Hold) / 6 (TEA)",
        "desc": "Código numérico del modo GNC: indica si la estación mantiene orientación fija (Attitude Hold), maniobra, equilibrio de par gravitatorio (TEA) o deriva libre (Free Drift).",
    },

    # GNC - Giroscopios CMG
    "USLAB000001": {
        "name": "CMG-1 Estado",
        "unit": "state",
        "subsystem": "GNC",
        "nominal": "1 (Online)",
        "desc": "Estado operativo del Giroscopio de Control de Momento #1. Volantes de inercia de 100 kg girando a 6.600 rpm que controlan la actitud usando solo electricidad, sin gastar combustible.",
    },
    "USLAB000002": {
        "name": "CMG-2 Estado",
        "unit": "state",
        "subsystem": "GNC",
        "nominal": "1 (Online)",
        "desc": "Estado operativo del Giroscopio de Control de Momento #2. La ISS necesita al menos 3 de los 4 CMGs activos para mantener control completo en los tres ejes.",
    },
    "USLAB000003": {
        "name": "CMG-3 Estado",
        "unit": "state",
        "subsystem": "GNC",
        "nominal": "1 (Online)",
        "desc": "Estado operativo del Giroscopio de Control de Momento #3 situado en la viga central Z1.",
    },
    "USLAB000004": {
        "name": "CMG-4 Estado",
        "unit": "state",
        "subsystem": "GNC",
        "nominal": "1 (Online)",
        "desc": "Estado operativo del Giroscopio de Control de Momento #4.",
    },
    "USLAB000011": {
        "name": "CMG Saturación Momento",
        "unit": "%",
        "subsystem": "GNC",
        "nominal": "10 % – 85 %",
        "desc": "Porcentaje de capacidad máxima de momento angular absorbido por los 4 CMGs. Si llega al 100 %, los giroscopios se saturan y deben descargarse con propulsores o gravedad.",
    },
    "USLAB000010": {
        "name": "CMG Momento Acumulado",
        "unit": "N·m·s",
        "subsystem": "GNC",
        "nominal": "0 – 19.500 N·m·s",
        "desc": "Momento angular total almacenado en los volantes de inercia al contrarrestar pares aerodinámicos y gravitatorios externos.",
    },

    # EPS - Articulaciones Paneles Solares (SARJ y BGA)
    "S0000003": {
        "name": "SARJ Estribor (Starboard)",
        "unit": "deg",
        "subsystem": "EPS",
        "nominal": "0° – 360° (continuo)",
        "desc": "Junta rotatoria alfa de 3 metros de diámetro que gira toda la estructura solar de estribor 360° completos una vez por órbita para seguir al Sol.",
    },
    "S0000004": {
        "name": "SARJ Babor (Port)",
        "unit": "deg",
        "subsystem": "EPS",
        "nominal": "0° – 360° (continuo)",
        "desc": "Junta rotatoria alfa principal del lado de babor. Compensa el movimiento orbital de la ISS alrededor de la Tierra.",
    },
    "S4000007": {
        "name": "Panel Solar 1A (BGA)",
        "unit": "deg",
        "subsystem": "EPS",
        "nominal": "0° – 360°",
        "desc": "Gimbal beta del ala solar 1A (estribor interior superior). Ajusta la inclinación estacional del Sol (ángulo beta) o pone el ala de canto en eclipse para reducir resistencia aerodinámica.",
    },
    "S4000008": {
        "name": "Panel Solar 3A (BGA)",
        "unit": "deg",
        "subsystem": "EPS",
        "nominal": "0° – 360°",
        "desc": "Gimbal beta del ala solar 3A (estribor interior inferior).",
    },
    "S6000007": {
        "name": "Panel Solar 1B (BGA)",
        "unit": "deg",
        "subsystem": "EPS",
        "nominal": "0° – 360°",
        "desc": "Gimbal beta del ala solar 1B (estribor exterior superior).",
    },
    "S6000008": {
        "name": "Panel Solar 3B (BGA)",
        "unit": "deg",
        "subsystem": "EPS",
        "nominal": "0° – 360°",
        "desc": "Gimbal beta del ala solar 3B (estribor exterior inferior).",
    },
    "P4000007": {
        "name": "Panel Solar 2A (BGA)",
        "unit": "deg",
        "subsystem": "EPS",
        "nominal": "0° – 360°",
        "desc": "Gimbal beta del ala solar 2A (babor interior superior).",
    },
    "P4000008": {
        "name": "Panel Solar 4A (BGA)",
        "unit": "deg",
        "subsystem": "EPS",
        "nominal": "0° – 360°",
        "desc": "Gimbal beta del ala solar 4A (babor interior inferior).",
    },
    "P6000007": {
        "name": "Panel Solar 2B (BGA)",
        "unit": "deg",
        "subsystem": "EPS",
        "nominal": "0° – 360°",
        "desc": "Gimbal beta del ala solar 2B (babor exterior superior).",
    },
    "P6000008": {
        "name": "Panel Solar 4B (BGA)",
        "unit": "deg",
        "subsystem": "EPS",
        "nominal": "0° – 360°",
        "desc": "Gimbal beta del ala solar 4B (babor exterior inferior).",
    },

    # EPS - Potencia Eléctrica
    "S4000001": {
        "name": "Canal 1A Voltaje",
        "unit": "V",
        "subsystem": "EPS",
        "nominal": "135 – 175 V DC",
        "desc": "Tensión continua del bus primario 1A. Sube hacia ~160–175 V bajo luz solar directa y cae hacia ~135–145 V durante los 37 minutos de eclipse al tirar de baterías de ion-litio.",
    },
    "S4000002": {
        "name": "Canal 1A Corriente (Sin telemetría viva)",
        "unit": "A",
        "subsystem": "EPS",
        "nominal": "0 A (canal inactivo)",
        "desc": "Intensidad de corriente del ala solar 1A. NASA no publica telemetría activa en este PUI (permanece en 0 A).",
    },
    "S4000004": {
        "name": "Canal 3A Voltaje",
        "unit": "V",
        "subsystem": "EPS",
        "nominal": "135 – 175 V DC",
        "desc": "Tensión continua del bus primario 3A (estribor).",
    },
    "S4000005": {
        "name": "Canal 3A Corriente (Sin telemetría viva)",
        "unit": "A",
        "subsystem": "EPS",
        "nominal": "0 A (canal inactivo)",
        "desc": "Intensidad de corriente del ala solar 3A (permanece en 0 A en el feed público).",
    },
    "P4000001": {
        "name": "Canal 2A Voltaje",
        "unit": "V",
        "subsystem": "EPS",
        "nominal": "135 – 175 V DC",
        "desc": "Tensión continua del bus primario 2A (babor).",
    },
    "P4000002": {
        "name": "Canal 2A Corriente (Sin telemetría viva)",
        "unit": "A",
        "subsystem": "EPS",
        "nominal": "0 A (canal inactivo)",
        "desc": "Intensidad de corriente del ala solar 2A (permanece en 0 A en el feed público).",
    },
    "P4000004": {
        "name": "Canal 4A Voltaje",
        "unit": "V",
        "subsystem": "EPS",
        "nominal": "135 – 175 V DC",
        "desc": "Tensión continua del bus primario 4A (babor).",
    },
    "P4000005": {
        "name": "Canal 4A Corriente (Sin telemetría viva)",
        "unit": "A",
        "subsystem": "EPS",
        "nominal": "0 A (canal inactivo)",
        "desc": "Intensidad de corriente del ala solar 4A (permanece en 0 A en el feed público).",
    },

    # TCS - Control Térmico
    "S1000001": {
        "name": "Bucle Térmico A (Amoníaco)",
        "unit": "kg/hr",
        "subsystem": "TCS",
        "nominal": "3.000 – 4.200 kg/hr",
        "desc": "Caudal de amoníaco anhidro líquido que circula por el circuito externo de estribor recogiendo calor de los equipos internos para expulsarlo al espacio.",
    },
    "S0000001": {
        "name": "Radiador Estribor (TRRJ)",
        "unit": "deg",
        "subsystem": "TCS",
        "nominal": "-180° a +180°",
        "desc": "Ángulo de la junta rotatoria térmica (TRRJ) de estribor. Orienta los radiadores blancos de canto hacia el Sol para evitar absorber calor y maximizar la radiación infrarroja al espacio frío.",
    },
    "P1000001": {
        "name": "Bucle Térmico B (Amoníaco)",
        "unit": "kg/hr",
        "subsystem": "TCS",
        "nominal": "3.000 – 4.200 kg/hr",
        "desc": "Caudal de amoníaco líquido en el circuito externo de babor (EATCS Loop B).",
    },
    "S0000002": {
        "name": "Radiador Babor (TRRJ)",
        "unit": "deg",
        "subsystem": "TCS",
        "nominal": "-180° a +180°",
        "desc": "Ángulo de orientación de los paneles radiadores térmicos del lado de babor (TRRJ Port).",
    },

    # ECLSS - Soporte Vital
    "USLAB000058": {
        "name": "Presión Cabina US Lab",
        "unit": "mmHg",
        "subsystem": "ECLSS",
        "nominal": "745 – 765 mmHg (~1 atm)",
        "desc": "Presión atmosférica total dentro del laboratorio Destiny. La ISS mantiene una atmósfera idéntica a la del nivel del mar en la Tierra (14.7 psi).",
    },
    "USLAB000059": {
        "name": "Temperatura Aire US Lab",
        "unit": "°C",
        "subsystem": "ECLSS",
        "nominal": "21.0 – 24.5 °C",
        "desc": "Temperatura media del aire respirable en cabina regulada por los intercambiadores de calor internos.",
    },
    "USLAB000053": {
        "name": "Presión Parcial O2",
        "unit": "mmHg",
        "subsystem": "ECLSS",
        "nominal": "155 – 168 mmHg (~21 %)",
        "desc": "Presión parcial de oxígeno en cabina, repuesta por electrólisis de agua en el sistema OGS.",
    },
    "USLAB000054": {
        "name": "Presión Parcial N2",
        "unit": "mmHg",
        "subsystem": "ECLSS",
        "nominal": "575 – 600 mmHg (~78 %)",
        "desc": "Presión parcial de nitrógeno inerte en cabina para mantener la mezcla respirable estándar.",
    },
    "USLAB000055": {
        "name": "Presión Parcial CO2",
        "unit": "mmHg",
        "subsystem": "ECLSS",
        "nominal": "1.5 – 4.5 mmHg",
        "desc": "Nivel de dióxido de carbono exhalado por la tripulación. Los depuradores CDRA lo mantienen por debajo de ~5 mmHg.",
    },
    "AIRLOCK000049": {
        "name": "Presión Esclusa Quest",
        "unit": "mmHg",
        "subsystem": "ECLSS",
        "nominal": "~760 mmHg (0 en EVA)",
        "desc": "Presión interna de la esclusa Quest. Cae a ~527 mmHg durante la pre-respiración previa a una caminata espacial y a ~0 mmHg durante la EVA.",
    },
}