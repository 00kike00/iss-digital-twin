FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPEN_BROWSER=0 \
    APP_HOST=0.0.0.0

# 1. Instalar dependencias primero para aprovechar la caché de capas de Docker
# (uv_build requiere README.md porque está declarado en pyproject.toml)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-dev

# 2. Copiar el código fuente y la interfaz web e instalar el paquete
COPY src ./src
COPY frontend ./frontend
COPY main.py ./
RUN uv sync --frozen --no-dev

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "uvicorn", "iss_digital_twin.backend:app", "--host", "0.0.0.0", "--port", "8000"]