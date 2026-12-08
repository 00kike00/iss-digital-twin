# 🛰️ ISS Digital Twin (SIL / HIL)

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165%2B-009688?logo=fastapi&logoColor=white)
![Three.js](https://img.shields.io/badge/3D-Three.js-000000?logo=threedotjs&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Tests](<https://img.shields.io/badge/pytest-20%20passed-22c55e?logo=pytest&logoColor=white>)
![Coverage](<https://img.shields.io/badge/coverage-67%25%20(96%25%20physics)-38bdf8>)

**Gemelo digital operacional de la Estación Espacial Internacional (ISS)** desarrollado para la asignatura de *Gemelos Digitales* (Universidad Intercontinental de la Empresa — UIE).

El sistema ingiere telemetría real en tiempo real desde **NASA ISSLIVE**, evalúa la calidad y continuidad del enlace tierra-espacio, propaga la dinámica orbital mediante integración numérica **RK4 + J2**, visualiza el estado cinemático y estructural en **2D/3D**, permite ensayar maniobras contrafactuales (*What-If*) y cierra el lazo de control contra un simulador de planta física (**SIL/HIL**) protegido por un motor de gobernanza.

---

## Tabla de Contenidos

1. [Propósito y Capacidades Principales](#1-propósito-y-capacidades-principales)
2. [Arquitectura y Flujo de Datos](#2-arquitectura-y-flujo-de-datos)
3. [Estructura del Repositorio](#3-estructura-del-repositorio)
4. [Requisitos e Instalación Reproducible](#4-requisitos-e-instalación-reproducible)
5. [Guía de Ejecución y Sostenimiento](#5-guía-de-ejecución-y-sostenimiento)
6. [Modelos Físicos, Calibración y Validación (24 h)](#6-modelos-físicos-calibración-y-validación-24-h)
7. [Verificación Automatizada (`pytest`)](#7-verificación-automatizada-pytest)
8. [Especificación de Interfaces (API y WebSocket)](#8-especificación-de-interfaces-api-y-websocket)
9. [Glosario Técnico](#9-glosario-técnico)

---

## 1. Propósito y Capacidades Principales

- **Monitorización Multidisciplinar en Tiempo Real (53 canales PUI):** Cobertura de los subsistemas `SYS` (reloj maestro y estado de enlace), `GNC` (efemérides J2000, cuaterniones LVLH, giróscopos CMG), `EPS` (8 buses eléctricos 1A–4B y juntas solares SARJ/BGA), `TCS` (bucles de amoníaco y radiadores TRRJ) y `ECLSS` (presión, temperatura y gases en cabina US Lab y esclusa Quest).
- **Gestión de Calidad del Dato y Continuidad Orbital (`RK4 + J2`):** Clasificación automática del estado de señal (`AOS`, `NASA_LOS`, `TWIN_OFFLINE`), control de frescura (`state_age_s`, `stale`) y propagación orbital autónoma durante pérdidas de cobertura satelital TDRS.
- **Consola Visual 2D / 3D Sincronizada:**
  - **Mapa Terrestre 2D (Leaflet + WGS84):** Traza pasada, predicción a 95 min, huella de visibilidad radioeléctrica y terminador día/noche en tiempo real.
  - **Órbita Espacial 2D (J2000):** Proyección en el plano orbital inercial con cono de sombra terrestre y superposición de órbitas simuladas.
  - **Maqueta 3D Interactiva (Three.js):** Orientación por cuaterniones LVLH, articulación dinámica de paneles solares y radiadores, vectores Nadir/Velocidad/Sol y resaltado visual ante alertas.
- **Laboratorio Contrafactual (*What-If*) y *Target Solver*:** Propagación paralela (órbita base vs. escenario simulado) ante impulsos propulsivos $\Delta v$ en ejes **RTN**, cálculo de propelente mediante la ecuación de **Tsiolkovsky**, proyección de saturación CMG/temperatura y cálculo inverso de maniobras (Vis-Viva + método de la secante).
- **Actuación Bidireccional HIL y Gobernanza:** Despacho de comandos hacia la planta física simulada (`:8001`) clasificados por nivel de riesgo (`LOW_RISK`, `MODERATE_RISK`, `CRITICAL_RISK`), validación de firma de operador, bloqueo físico si $\vert{}\Delta v\vert{} > 5{,}0\text{ m/s}$ y bitácora de auditoría UTC.
- **Banco de Pruebas Sintético:** Inyección temporal en memoria RAM de cortes TDRS, eclipses o anomalías de sensores para validar reglas de diagnóstico sin alterar el activo real ni el histórico Parquet.

---

## 2. Arquitectura y Flujo de Datos

```text
┌───────────────────────────┐      ┌────────────────────────────────────────┐
│  NASA ISSLIVE (Lightstr.) │      │   Simulador Planta Física HIL (:8001)  │
│  53 canales PUI en vivo   │      │   iss_plant_sim/app.py                 │
└─────────────┬─────────────┘      └───────────────────┬────────────────────┘
              │ Streaming HTTPS                        │ HTTP REST (/telemetry, /command)
              ▼                                        ▼
┌───────────────────────────────────────────────────────────────────────────┐
│  CAPA DE INGESTA, CALIDAD DEL DATO Y ESTADO COMPARTIDO (telemetry_core.py)│
│  • Conversión de unidades y validación V/Q/K (stale, status_class)        │
│  • Detección de enlace (AOS / NASA_LOS / TWIN_OFFLINE) y state_age_s      │
│  • Capa aislada de inyección sintética en RAM (/telemetry/override)       │
└─────────────┬────────────────────────────────────────┬────────────────────┘
              │                                        │
              ▼                                        ▼
┌───────────────────────────┐      ┌────────────────────────────────────────┐
│  LAGO DE DATOS PARQUET    │      │  MOTOR FÍSICO Y SERVICIOS (:8000)      │
│  recorder.py (Zstd)       │      │  • physics.py (RK4+J2, Sol, ángulo β)  │
│  • telemetry_events       │      │  • simulation.py (What-If, Gobernanza) │
│  • context_1hz            │      │  • alerts.py (Diagnóstico y eclipses)  │
│  • predictions            │      │  • crew_service.py (Tripulación LL2)   │
└───────────────────────────┘      └───────────────────┬────────────────────┘
                                                       │ WebSocket (/ws, 1 Hz) + REST
                                                       ▼
                                   ┌────────────────────────────────────────┐
                                   │  CONSOLA WEB INTERACTIVA (index.html)  │
                                   │  Mapa WGS84 · Órbita J2000 · ISS 3D    │
                                   └────────────────────────────────────────┘
```

---

## 3. Estructura del Repositorio

```text
iss-digital-twin/
├── frontend/
│   └── index.html                     # Interfaz web completa (Leaflet 2D, Three.js 3D, WebSocket)
├── src/
│   ├── iss_digital_twin/
│   │   ├── __init__.py                # Exportación de punto de entrada principal
│   │   ├── backend.py                 # Servidor FastAPI (:8000), flujo WS /ws y endpoints REST
│   │   ├── telemetry_core.py          # Cliente Lightstreamer ISSLIVE, estado compartido e inyección
│   │   ├── channels.py                # Catálogo técnico de 53 canales PUI y rangos nominales
│   │   ├── physics.py                 # Propagador orbital RK4+J2, eclipse y ángulo beta solar
│   │   ├── simulation.py              # Simulador contrafactual What-If, Target Solver y gobernanza
│   │   ├── alerts.py                  # Predicción de eclipses y evaluación de alertas operativas
│   │   ├── crew_service.py            # Consulta de tripulación activa (Launch Library 2 + caché)
│   │   └── recorder.py                # Grabador asíncrono a lago de datos Parquet (compresión Zstd)
│   ├── iss_plant_sim/
│   │   └── app.py                     # Simulador de planta física acoplada (:8001) para lazo HIL
│   ├── validate_24h.py                # Limpieza de captura 24 h y evaluación de error RK4+J2
│   ├── calibrate_nominal_ranges.py    # Calibración estadística (P05–P95) de rangos nominales
│   └── generate_validation_plots.py   # Generación de gráficas de validación y disponibilidad
├── tests/
│   ├── conftest.py                    # Configuración de sys.path para ejecución de pytest
│   ├── test_iss_digital_twin.py       # Suite de pruebas del gemelo digital (14 tests)
│   └── test_iss_plant_sim.py          # Suite de pruebas de física y planta HIL (6 tests)
├── data/                              # Caché de tripulación, lago Parquet y rangos calibrados
├── Dockerfile                         # Imagen reproducible basada en uv + Python 3.12 (bookworm-slim)
├── docker-compose.yml                 # Orquestación simultánea de iss-digital-twin (:8000) e iss-plant-sim (:8001)
├── main.py                            # Script de arranque directo desde la raíz
├── pyproject.toml                     # Dependencias, scripts y configuración de pytest
└── uv.lock                            # Archivo de bloqueo para entorno reproducible
```

---

## 4. Requisitos e Instalación Reproducible

El proyecto admite dos modalidades de despliegue completamente reproducibles a partir del archivo de bloqueo `uv.lock`:

- **Opción A — Contenedores (Recomendada):** Docker Engine y Docker Compose v2.
- **Opción B — Ejecución nativa:** Python `>= 3.12` y el gestor de paquetes [`uv`](https://docs.astral.sh/uv/).

Clona el repositorio:

```bash
git clone [https://github.com/00kike00/iss-digital-twin.git](https://github.com/00kike00/iss-digital-twin.git)
cd iss-digital-twin
```

Si vas a ejecutarlo de forma nativa sin Docker, sincroniza el entorno virtual exacto:

```bash
uv sync
```

---

## 5. Guía de Ejecución y Sostenimiento

### A. Despliegue Completo con Docker Compose (Recomendado — SIL / HIL)

El fichero `docker-compose.yml` construye la imagen definida en `Dockerfile` (`ghcr.io/astral-sh/uv:python3.12-bookworm-slim` con instalación congelada `--frozen`) y levanta simultáneamente ambos servicios:

- **`iss-plant-sim` (`http://127.0.0.1:8001`):** Simulador de planta física HIL.
- **`iss-digital-twin` (`http://127.0.0.1:8000`):** Backend FastAPI y consola web, enlazado internamente mediante `PLANT_URL=http://iss-plant-sim:8001`, con `OPEN_BROWSER=0` y persistencia de datos montada en `./data:/app/data`.

Para construir y arrancar ambos contenedores:

```bash
docker compose up --build
```

*(Añade `-d` para ejecutarlo en segundo plano: `docker compose up --build -d`)*

Una vez iniciados los servicios, abre `http://127.0.0.1:8000` en tu navegador.

### B. Ejecución Local: Modo Estándar (Telemetría en Vivo + What-If)

Arranca el servidor del gemelo digital en `http://127.0.0.1:8000` (abre automáticamente el navegador):

```bash
uv run iss-digital-twin
```

*(Alternativa equivalente: `uv run python main.py`)*

### C. Ejecución Local: Modo Lazo Cerrado HIL (2 Terminales)

Para operar la pestaña **ACTUACIÓN HIL** sin Docker con respuesta física en tiempo real, ejecuta ambos servicios en dos terminales independientes:

1. **Terminal 1 — Simulador de planta física (`:8001`):**
   ```bash
   uv run uvicorn iss_plant_sim.app:app --host 127.0.0.1 --port 8001
   ```
2. **Terminal 2 — Backend y consola del gemelo (`:8000`):**
   ```bash
   uv run iss-digital-twin
   ```

### D. Grabación Continua a Lago de Datos Parquet

Para capturar telemetría histórica en segundo plano particionada por fecha (`data/parquet/`):

```bash
uv run python -m iss_digital_twin.recorder --out data/parquet --flush-sec 60
```

### E. Parada, Copia de Seguridad y Restauración

- **Parada controlada:**
  - **Con Docker Compose:** Ejecuta `docker compose down` (o pulsa `Ctrl + C` si se lanzó en primer plano).
  - **En ejecución local:** Pulsa `Ctrl + C` en la terminal.
  - En ambos modos, el gestor `lifespan` de FastAPI y `ParquetRecorder` vacían automáticamente los buffers en memoria a disco antes de detener el proceso.
- **Copia de seguridad:** Respalda la carpeta `data/` (`data/parquet/` para telemetría histórica, `data/parquet_clean/` para rangos calibrados y `data/iss_crew.json` para la caché de tripulación).
- **Restauración:** Copia la carpeta `data/` respaldada en la raíz del proyecto en la máquina destino antes de arrancar `docker compose up` o `uv run iss-digital-twin`; el endpoint `/catalog` cargará automáticamente `data/parquet_clean/nominal_ranges.json`.

---

## 6. Modelos Físicos, Calibración y Validación (24 h)

El gemelo ha sido calibrado y validado frente a una captura continua de **23,66 horas** (**15,3 órbitas completas** de la ISS):

- **Continuidad de enlace observada:** `86,85 %` en `AOS` (recepción directa), `12,84 %` en `NASA_LOS` (huecos de cobertura satelital TDRS puenteados por `RK4 + J2`) y `0,32 %` en `TWIN_OFFLINE`.
- **Predicción geométrica de eclipses:** **99,96 %** de acierto en la clasificación insolación/sombra frente a los ciclos reales de caída de tensión en buses EPS.
- **Calibración estadística:** Cálculo de envolventes nominales mediante percentiles `P05–P95` sobre telemetría filtrada (`stale == False`).

Para reproducir el pipeline de validación y regenerar las figuras:

```bash
# 1. Limpiar captura cruda y calcular MAE, RMSE y P95 del propagador orbital
uv run python src/validate_24h.py

# 2. Calibrar rangos nominales (P05–P95) para los 53 canales PUI
uv run python src/calibrate_nominal_ranges.py

# 3. Generar gráficas de validación orbital y disponibilidad de enlace
uv run python src/generate_validation_plots.py
```

---

## 7. Verificación Automatizada (`pytest`)

La suite de pruebas verifica de forma aislada (sin dependencia de red externa ni apertura de navegador) la física orbital, la simulación contrafactual, las reglas de gobernanza, el motor de alertas, la persistencia Parquet y los contratos HTTP de ambos servicios:

```bash
# Ejecutar toda la batería de pruebas
uv run pytest -v

# Ejecutar pruebas con informe de cobertura por módulo
uv run pytest -v --cov=iss_digital_twin --cov=iss_plant_sim --cov-report=term-missing
```

| Módulo / Suite                    |                    Pruebas                    |       Estado       |       Cobertura       |
| :--------------------------------- | :--------------------------------------------: | :----------------: | :-------------------: |
| `iss_digital_twin/channels.py`   |          Catálogo de 53 canales PUI          |      ✅ PASS      |    **100 %**    |
| `iss_plant_sim/app.py`           |   Planta física HIL, ecuaciones y endpoints   |   ✅ PASS (6/6)   |    **99 %**    |
| `iss_digital_twin/physics.py`    | Integrador RK4+J2, eclipse y ángulo $\beta$ |      ✅ PASS      |    **96 %**    |
| `iss_digital_twin/backend.py`    |     API REST, inyección y contratos HTTP     |      ✅ PASS      |    **78 %**    |
| `iss_digital_twin/simulation.py` |      What-If, Target Solver y gobernanza      |      ✅ PASS      |    **73 %**    |
| `iss_digital_twin/alerts.py`     |      Diagnóstico operacional y eclipses      |      ✅ PASS      |    **68 %**    |
| **Total Suite (`tests/`)** |      **20 / 20 pruebas superadas**      | **✅ 100 %** | **67 % global** |

---

## 8. Especificación de Interfaces (API y WebSocket)

### Servidor Principal del Gemelo Digital (`http://127.0.0.1:8000`)

| Método  | Ruta                          | Descripción                                                                                |
| :------- | :---------------------------- | :------------------------------------------------------------------------------------------ |
| `GET`  | `/`                         | Sirve la consola web interactiva (`frontend/index.html`).                                 |
| `WS`   | `/ws`                       | Flujo en tiempo real (1 Hz) con estado orbital, actitud 3D, canales y alertas.              |
| `GET`  | `/catalog`                  | Catálogo de 53 canales PUI con unidades, descripción y rangos calibrados.                 |
| `GET`  | `/alerts`                   | Estado de enlace, predicción de próximo eclipse, alertas activas e historial UTC.         |
| `GET`  | `/crew`                     | Tripulación activa a bordo (`?refresh=true` fuerza consulta a Launch Library 2).         |
| `POST` | `/simulate/what-if`         | Propagación contrafactual paralela (órbita base vs. maniobra RTN y perturbaciones).       |
| `POST` | `/simulate/target-solver`   | Cálculo inverso de vector $\Delta v$ para alcanzar $\Delta a$, altitud o inclinación. |
| `GET`  | `/actuation/status`         | Estado de conexión con la planta HIL (`:8001`) y registro de auditoría.                 |
| `POST` | `/actuation/dispatch`       | Envío de comandos de control filtrados por el motor de gobernanza.                         |
| `POST` | `/telemetry/override`       | Inyección sintética temporal de enlace, eclipse o canales PUI para pruebas.               |
| `POST` | `/telemetry/override/clear` | Restaura la lectura directa desde el flujo vivo NASA ISSLIVE.                               |

### Simulador de Planta Física HIL (`http://127.0.0.1:8001`)

| Método  | Ruta           | Descripción                                                                                                               |
| :------- | :------------- | :------------------------------------------------------------------------------------------------------------------------- |
| `GET`  | `/health`    | Comprobación de disponibilidad y reloj de simulación (`sim_utc`).                                                      |
| `GET`  | `/telemetry` | Lectura de sensores simulados en formato PUI compatible con ISSLIVE.                                                       |
| `POST` | `/command`   | Ejecución física de consignas (`SET_SOLAR_TRACKING`, `SET_RADIATOR_GAIN`, `CMG_DESATURATE`, `ORBIT_REBOOST_DV`). |

---

## 9. Glosario Técnico

- **AOS / LOS (*Acquisition / Loss of Signal*):** Estados de adquisición o pérdida de cobertura radioeléctrica entre la ISS y la constelación geoestacionaria **TDRS** de la NASA.
- **PUI (*Program Unique Identifier*):** Código identificador unívoco de cada parámetro de telemetría en la arquitectura de datos de la ISS (ej. `USLAB000032`).
- **J2000 (ECI):** Sistema de referencia inercial geocéntrico empleado para expresar vectores de posición y velocidad orbital.
- **LVLH (*Local Vertical, Local Horizontal*):** Marco de referencia orbital local en el que la ISS mantiene orientada su estructura respecto a la Tierra (Nadir) y su vector velocidad.
- **RTN (*Radial, Tangential, Normal*):** Sistema de coordenadas orbitales locales usado para descomponer maniobras propulsivas $\Delta v$.
- **CMG (*Control Moment Gyroscope*):** Volantes de inercia de control de actitud que estabilizan la estación sin consumo de propelente.
- **SARJ / BGA / TRRJ:** Juntas rotatorias principales de los paneles solares (*Solar Alpha Rotary Joint*), gimbals individuales de ala (*Beta Gimbal Assembly*) y juntas de los radiadores térmicos (*Thermal Radiator Rotary Joint*).
- **SIL / HIL (*Software / Hardware-in-the-Loop*):** Arquitectura de verificación en lazo cerrado donde el gemelo digital interactúa bidireccionalmente con un modelo o planta física simulada.
