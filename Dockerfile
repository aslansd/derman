FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_DEV=1

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

RUN uv pip install --system --no-cache ".[api]"

EXPOSE 8765
CMD ["derman", "serve", "--host", "0.0.0.0", "--port", "8765", "--backend", "mock"]