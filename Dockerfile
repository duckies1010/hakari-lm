# syntax=docker/dockerfile:1

# === Stage 1: Builder (locked production dependencies + wheel install via uv) ===
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Cache dependency layer separately from application source
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src/ src/
COPY configs/ configs/
RUN uv sync --locked --no-dev --no-editable

# === Stage 2: Minimal Non-Root Runtime ===
FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# CIS Docker 4.1: dedicated unprivileged runtime user
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin hakari \
    && mkdir -p /app/logs /app/runs \
    && chown -R hakari:hakari /app \
    && chmod 700 /app/logs /app/runs

COPY --from=builder --chown=hakari:hakari /app/.venv /app/.venv
COPY --from=builder --chown=hakari:hakari /app/configs /app/configs

USER hakari

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "hakari_lm.target_lab.main:app", "--host", "0.0.0.0", "--port", "8000"]
