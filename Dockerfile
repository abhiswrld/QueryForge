FROM python:3.12-slim

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY data ./data
COPY training ./training
COPY eval ./eval
COPY backend ./backend

RUN uv sync --frozen --no-dev --extra backend --extra eval

# Download BIRD dev SQLite databases (~330 MB zip, cleaned after extract) for read-only sandbox execution.
ARG DOWNLOAD_BIRD_DEV=1
RUN if [ "$DOWNLOAD_BIRD_DEV" = "1" ]; then uv run --no-sync python -m data.download_bird --splits dev --cleanup-zips; fi

ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uv run --no-sync uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
