# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

# Chromium is a few hundred MB. Build with --build-arg WITH_BROWSER=false for a
# slim image if you only want structural arbitrage, which needs no browser.
ARG WITH_BROWSER=true

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PLAYWRIGHT_BROWSERS_PATH=/opt/pw-browsers

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates tini sqlite3 jq \
 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY polyagent ./polyagent

RUN pip install --upgrade pip && pip install .

RUN if [ "$WITH_BROWSER" = "true" ]; then \
        pip install "playwright>=1.44" && playwright install --with-deps chromium; \
    fi

# The agent holds a trading key; it has no business running as root.
RUN useradd --create-home --uid 10001 agent \
 && mkdir -p /app/var \
 && chown -R agent:agent /app /opt/pw-browsers 2>/dev/null || chown -R agent:agent /app
USER agent

VOLUME ["/app/var"]

# tini reaps the browser's zombie children and forwards SIGTERM, which is what
# lets `docker compose restart` shut the agent down cleanly instead of killing it
# mid-write to SQLite.
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["polyagent"]
