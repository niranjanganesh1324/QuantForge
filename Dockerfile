FROM python:3.14.3-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.16 /uv /uvx /bin/

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY data ./data
COPY tests ./tests
COPY Makefile ./

RUN uv sync --frozen --no-dev --extra dev

CMD ["sh", "-c", "uv run --no-sync pytest -q && uv run --no-sync quantforge evaluate --benchmark"]
