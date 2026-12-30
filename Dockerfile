FROM python:3.12-slim AS build
WORKDIR /app
RUN pip install --no-cache-dir uv==0.13.9
COPY pyproject.toml ./
COPY src ./src
RUN uv venv /app/.venv && \
    uv pip install --python /app/.venv/bin/python --no-cache .

FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && \
    apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /app/.venv /app/.venv
COPY --chown=65534:65534 src src
COPY --chown=65534:65534 configs configs
COPY --chown=65534:65534 scripts scripts
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app/src OMP_NUM_THREADS=2
USER 65534
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]
CMD ["uvicorn", "defect_vision.api:app", "--host", "0.0.0.0", "--port", "8000"]
