# One image for every service: dashboard, API and the daily scheduler.
FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    TZ=Asia/Jakarta
WORKDIR /app

# Dependencies first, so code edits don't reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra postgres --no-install-project

COPY src ./src
COPY config ./config
COPY app.py ./
COPY .streamlit ./.streamlit
RUN uv sync --frozen --no-dev --extra postgres

# Personal files (CV text, CV profiles, active profile) live in a volume, never in the image.
RUN useradd --create-home --uid 1000 offerpath && mkdir -p /app/data && chown offerpath /app/data
USER offerpath
VOLUME /app/data

EXPOSE 8501 8000
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
